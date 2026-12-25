"""Compare pilot checkpoints on validation windows excluded from progress checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from haru.runtime import atomic_json
from haru.v4_audit import count_edits
from haru.v4_model import Config, Decoder
from haru.v4_pilot import backend_for, read_rows, target_counts, verify_sample


def signed_differences(losses, baseline, counts=None):
    reference = np.asarray(losses[baseline], dtype=np.float64)
    if counts is not None:
        counts = np.asarray(counts, dtype=np.float64)
        if counts.shape != reference.shape or not np.isfinite(counts).all() or np.any(counts <= 0):
            raise ValueError("Need a positive target count for each window")
    result = {}
    for arm, rows in losses.items():
        values = np.asarray(rows, dtype=np.float64)
        if values.shape != reference.shape or not values.size or not np.isfinite(values).all():
            raise ValueError("Need finite scores on exactly the same windows")
        differences = values - reference
        result[arm] = dict(
            nll=float(np.average(values, weights=counts)),
            delta=float(np.average(differences, weights=counts)),
            fraction_better=float(np.mean(differences < 0)),
        )
    return result


@torch.inference_mode()
def assess(folder, hashes, valid, device, batch, offset, limit, final=False, *, expected_pad=None):
    filename = "model.pt" if final else "resume.pt"
    checkpoint = torch.load(folder / filename, map_location="cpu", weights_only=True)
    if "identity" not in checkpoint:
        raise ValueError("This checkpoint predates the paired comparison metadata")
    meta = checkpoint["identity"]
    pad = meta.get("pad_id", -100)
    if expected_pad is not None and expected_pad != pad:
        raise ValueError("Checkpoint and data disagree about padding")
    if final and checkpoint["completed"] != meta["updates"]:
        raise ValueError("Expected the last update of the pilot")
    if hashes != meta["hashes"] or meta["eval_rows"] > offset:
        raise ValueError("Wrong sample or a validation window used for progress checks")
    model = Decoder(Config(**meta["config"]))
    model.load_state_dict(checkpoint["model"])
    model.eval().to(device)
    learning = dict(
        updates=checkpoint["completed"],
        seconds=checkpoint["elapsed"],
        history=checkpoint["history"],
        seed=meta["seed"],
        order=meta["order"],
        batch=meta["batch"],
        lr=meta["lr"],
        muon_lr=meta["muon_lr"],
        warmup=meta["warmup"],
        review_every=meta["review_every"],
        config=meta["config"],
        params=sum(p.numel() for p in model.parameters()),
    )
    del checkpoint
    stats = torch.zeros(6, dtype=torch.float64, device=device)
    backend = backend_for(device, "auto")
    kernel = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
    }[backend]
    dtype = torch.bfloat16 if backend == "flash" else torch.float16
    losses = []
    sample = valid[offset : offset + limit]
    if len(sample) != limit or min(limit, batch) < 1:
        raise ValueError("Not enough held-out rows for this request")
    counts = target_counts(sample, pad)
    learning.update(pad_id=pad, targets=int(counts.sum()))
    chunk = meta.get("loss_chunk", 0)
    with sdpa_kernel(kernel), torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
        for start in range(0, len(sample), batch):
            row = torch.as_tensor(np.array(sample[start : start + batch], dtype=np.int64), device=device)
            ids, targets = row[:, :-1], row[:, 1:]
            if chunk:
                nll = model.token_losses(ids, targets, pad=pad, chunk=chunk)
            else:
                if model.cfg.mode == "hunsu":
                    scores, draft, gate = model(ids, compare=True)
                    stats += count_edits(scores, draft, gate, targets)
                    del draft, gate
                else:
                    scores = model(ids)
                nll = F.cross_entropy(
                    scores.flatten(0, 1), targets.reshape(-1), ignore_index=pad, reduction="none"
                ).view_as(targets)
                del scores
            totals = nll.sum(1).cpu().numpy()
            losses.extend((totals / counts[start : start + len(row)]).tolist())
    hits, draft_hits, fixes, regressions, gate_sum, n = stats.tolist()
    if n:
        learning["review"] = dict(
            tokens=int(n),
            correct=int(hits),
            draft_correct=int(draft_hits),
            fixes=int(fixes),
            regressions=int(regressions),
            mean_gate=gate_sum / n,
        )
    return losses, learning


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--offset", type=int, default=1024)
    p.add_argument("--limit", type=int, default=2048)
    p.add_argument("--final", action="store_true", help="Read model.pt at the last update of each pilot")
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    meta = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    hashes = verify_sample(args.data, meta)
    valid = read_rows(args.data, meta, "valid")
    pad = meta.get("pad_id", -100)
    counts = target_counts(valid[args.offset : args.offset + args.limit], pad)
    losses, details = {}, {}
    for folder in args.folders:
        name = folder.name
        if name in losses:
            raise ValueError("Use distinct run names")
        losses[name], details[name] = assess(
            folder,
            hashes,
            valid,
            torch.device(args.device),
            args.batch,
            args.offset,
            args.limit,
            args.final,
            expected_pad=pad,
        )
        print(name, np.average(losses[name], weights=counts), flush=True)
    for key in ("updates", "seed", "order", "batch"):
        if len({r[key] for r in details.values()}) != 1:
            raise ValueError(f"Cannot pair runs with different {key}")
    baseline = args.folders[0].name
    atomic_json(
        args.output,
        dict(
            sample=hashes,
            offset=args.offset,
            limit=args.limit,
            baseline=baseline,
            summary=signed_differences(losses, baseline, counts),
            runs=details,
        ),
    )


if __name__ == "__main__":
    main()
