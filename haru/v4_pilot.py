"""Run one bounded training experiment on a prepared English pilot sample."""

import argparse
import hashlib
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from haru.runtime import atomic_json
from haru.v4_model import Config, Decoder


def backend_for(device, requested):
    if device.type == "cpu":
        if requested not in ("auto", "math"):
            raise ValueError("Flash and efficient attention require CUDA")
        return "math"
    if requested != "auto":
        return requested
    return "flash" if torch.cuda.get_device_capability(device)[0] >= 8 else "efficient"


def read_rows(root, meta, split):
    info = meta[split]
    shape = (info["windows"], meta["length"] + 1)
    path = root / f"{split}.bin"
    if path.stat().st_size != math.prod(shape) * 2 or shape[0] < 1:
        raise ValueError(f"Invalid {split} file size")
    return np.memmap(path, mode="r", dtype="<u2", shape=shape)


def review_loss(scores, draft, edit, targets):
    """Train the gate to recognize a missed next token and protect correct drafts."""
    correct = draft.argmax(-1) == targets
    after = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction="none")
    before = F.cross_entropy(draft.flatten(0, 1), targets.flatten(), reduction="none")

    # Equal total weight for mistakes and correct predictions when both are present.
    def average(values, mask):
        return (values * mask).sum() / mask.sum().clamp_min(1)

    gate = F.binary_cross_entropy_with_logits(edit, (~correct).float(), reduction="none")
    classification = (average(gate, correct) + average(gate, ~correct)) / 2
    keep = average((after - before).relu(), correct.flatten())
    return after.mean() + 0.05 * classification + 0.1 * keep


def run(args, config=None):
    device = torch.device(args.device)
    meta = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    cfg = config or Config(vocab=meta["vocab"], mode=args.mode, steps=args.steps)
    if args.review_every < 0 or (args.review_every and cfg.mode != "hunsu"):
        raise ValueError("Review supervision requires Hunsu and a positive interval")
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    if cfg.vocab != meta["vocab"] or meta["length"] > cfg.context or min(args.batch, args.updates, args.eval_rows) < 1:
        raise ValueError("Invalid pilot dimensions")
    if args.batch * args.updates > len(train):
        raise ValueError("Use at most one shuffled pass in the pilot")
    backend = backend_for(device, args.backend)
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda and torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    kernel = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
    }[backend]
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    model = Decoder(cfg)
    # The extra edit projection must not change the initial weights of the common blocks.
    if cfg.mode == "hunsu":
        torch.manual_seed(args.seed)
        base = Decoder(Config(**{**asdict(cfg), "mode": "dense", "steps": 1}))
        model.load_state_dict(base.state_dict(), strict=False)
        del base
    model.to(device)
    matrices = [p for p in model.parameters() if p.ndim == 2 and p is not model.embedding.weight]
    adam = list(model.parameters())
    optimizers = []
    if args.muon_lr:
        if args.muon_lr < 0 or not hasattr(torch.optim, "Muon"):
            raise ValueError("Use a positive Muon learning rate and a PyTorch build with Muon")
        adam = [p for p in adam if p.ndim != 2 or p is model.embedding.weight]
        optimizers.append((torch.optim.Muon(matrices, lr=args.muon_lr, weight_decay=0.01), args.muon_lr))
    optimizers.append((torch.optim.AdamW(adam, lr=args.lr, betas=(0.9, 0.95), fused=cuda), args.lr))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16, init_scale=1024)
    order = np.random.default_rng(args.seed).permutation(len(train))

    def loss(rows, bypass=False, supervise=False):
        batch = torch.as_tensor(np.asarray(rows, dtype=np.int64), device=device)
        with torch.autocast("cuda", dtype=dtype) if cuda else nullcontext():
            if supervise:
                return review_loss(*model(batch[:, :-1], compare=True), batch[:, 1:])
            scores = model(batch[:, :-1], bypass=bypass)
            return F.cross_entropy(scores.flatten(0, 1), batch[:, 1:].reshape(-1))

    @torch.no_grad()
    def evaluate(bypass=False):
        sample = valid[: args.eval_rows]
        total = 0.0
        for start in range(0, len(sample), args.batch):
            rows = sample[start : start + args.batch]
            total += float(loss(rows, bypass)) * len(rows)
        return total / len(sample)

    def clock():
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    with sdpa_kernel(kernel):
        initial = evaluate()
        start = clock()
        skipped = 0
        for step in range(args.updates):
            pos = step * args.batch
            for optimizer, lr in optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = lr * min(1.0, (step + 1) / min(20, args.updates))
                optimizer.zero_grad(set_to_none=True)
            supervise = args.review_every and (step + 1) % args.review_every == 0
            value = loss(train[order[pos : pos + args.batch]], supervise=supervise)
            scaler.scale(value).backward()
            for optimizer, _ in optimizers:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            old_scale = scaler.get_scale()
            for optimizer, _ in optimizers:
                scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < old_scale)
            if step == 0 or (step + 1) % 50 == 0:
                print(cfg.mode, step + 1, float(value.detach()), flush=True)
        seconds = clock() - start
        final = evaluate()
        bypass = evaluate(True)
    if skipped or not all(math.isfinite(x) for x in (initial, final, bypass)):
        raise RuntimeError(f"Unstable run with {skipped} skipped steps. No checkpoint saved.")
    tokens = args.batch * args.updates * meta["length"]
    report = dict(
        config=asdict(cfg),
        parameters=sum(p.numel() for p in model.parameters()),
        source=meta,
        device=torch.cuda.get_device_name(device) if cuda else "cpu",
        torch=str(torch.__version__),
        backend=backend,
        precision=str(dtype) if cuda else "float32",
        seed=args.seed,
        review_every=args.review_every,
        muon_lr=args.muon_lr,
        order_sha256=hashlib.sha256(order[: args.batch * args.updates].astype("<i8").tobytes()).hexdigest(),
        lr=args.lr,
        updates=args.updates,
        batch=args.batch,
        validation_rows=min(args.eval_rows, len(valid)),
        tokens=tokens,
        seconds=seconds,
        tokens_per_second=tokens / seconds,
        initial_nll=initial,
        final_nll=final,
        bypass_nll=bypass,
    )
    torch.save({"model": model.state_dict(), "config": asdict(cfg)}, args.output / "model.pt")
    atomic_json(args.output / "report.json", report)
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--backend", choices=["auto", "flash", "efficient", "math"], default="auto")
    p.add_argument("--mode", choices=["dense", "control", "loop", "hunsu"], default="dense")
    p.add_argument("--review-every", type=int, default=0)
    p.add_argument("--muon-lr", type=float, default=0.0)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--updates", type=int, default=256)
    p.add_argument("--eval-rows", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.0008)
    p.add_argument("--seed", type=int, default=1337)
    return p


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args())))
