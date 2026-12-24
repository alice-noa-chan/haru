"""Compare training schedules by scoring only the exported dense backbone."""

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from haru.architecture.vocabulary import JointReview
from haru.profiles import load_profile, verify_profile_data
from haru.review_schedule import POLICIES, strength
from haru.runtime import atomic_json
from haru.v4_pilot import backend_for, read_rows, save_atomic, verify_sample


def checksum(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def indices(size, valid_size, seed, updates, batch, start, count):
    if (
        min(batch, updates, count) < 1
        or updates < 2
        or start < 0
        or start + count > valid_size
        or batch * updates > size
    ):
        raise ValueError("Keep training and validation inside the sample")
    train = np.random.default_rng(seed).permutation(size)[: updates * batch]
    valid = np.random.default_rng(671).permutation(valid_size)[start : start + count]
    return train.reshape(updates, batch), valid


def optimizers(base, reader, lr, muon):
    matrices = [p for p in base.parameters() if p.ndim == 2 and p is not base.embedding.weight]
    adam = list(base.parameters())
    result = []
    if muon:
        adam = [p for p in adam if p.ndim != 2 or p is base.embedding.weight]
        result.append(torch.optim.Muon(matrices, lr=muon, weight_decay=0.01))
    groups = [dict(params=adam, lr=lr)]
    if reader is not None:
        groups.append(dict(params=reader.parameters(), lr=0.002))
    result.append(torch.optim.AdamW(groups, betas=(0.9, 0.95), fused=base.embedding.weight.is_cuda))
    for opt in result:
        for group in opt.param_groups:
            group["peak"] = group["lr"]
    return result


@torch.inference_mode()
def measure(base, valid, batch):
    losses, counts = [], []
    for x in valid.split(batch):
        logits = base(x[:, :-1])
        y = x[:, 1:]
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").reshape_as(y)
        losses.append(loss.mean(1))
        counts.append((logits.argmax(-1) == y).sum(1))
    values = torch.cat(losses).double().cpu()
    if not torch.isfinite(values).all():
        raise ValueError("Invalid validation loss")
    return dict(nll=values.mean().item(), correct=int(torch.cat(counts).sum()), rows=values.tolist())


def precision(device):
    if device.type == "cpu":
        return torch.float32
    # A T4 can emulate bfloat16, but only float16 runs natively on its tensor cores.
    return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16


def fit(base, policy, train, valid, settings, *, auxiliary=None):
    device = base.embedding.weight.device
    cuda = device.type == "cuda"
    dtype = precision(device)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16, init_scale=1024)
    joint = policy != "dense"
    torch.manual_seed(settings["seed"] + 10000)
    model = JointReview(base, "last" if policy == "final" else "middle").to(device) if joint else base
    opts = optimizers(base, model.reader if joint else None, settings["lr"], settings["muon"])
    steps = len(train)
    checks = {steps // 4, steps // 2, steps} - {0}
    report = dict(parameters=sum(p.numel() for p in model.parameters()), checkpoints={})
    start = time.perf_counter()
    for i, x in enumerate(train):
        for opt in opts:
            opt.zero_grad(set_to_none=True)
            for group in opt.param_groups:
                group["lr"] = group["peak"] * min(1, (i + 1) / settings["warmup"])
        dose = strength(policy, i, steps)
        with torch.autocast(device.type, dtype=dtype, enabled=cuda):
            inputs = x[:, :-1]
            logits = model(inputs, strength=dose, detach_source=policy == "detached") if joint else base(inputs)
            loss = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
            if auxiliary is not None:
                loss = loss + auxiliary(base, i)
        scaler.scale(loss).backward()
        for opt in opts:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        for opt in opts:
            scaler.step(opt)
        scaler.update()
        if i == 0:
            report["initial_loss"] = float(loss.detach())
        if i + 1 in checks:
            with torch.autocast(device.type, dtype=dtype, enabled=cuda):
                record = measure(base, valid, len(x))
            report["checkpoints"][str(i + 1)] = record
            print(settings["seed"], policy, i + 1, round(record["nll"], 6), record["correct"], flush=True)
    report["seconds"] = time.perf_counter() - start
    return report


def run(args):
    profile = load_profile("sora")
    meta = json.loads((args.data / "manifest.json").read_bytes())
    hashes = verify_sample(args.data, meta)
    verify_profile_data(profile, meta, hashes)
    if meta["length"] != 256 or meta["vocab"] != profile.config.vocab or "pad_id" in meta:
        raise ValueError("Use the filtered 256-token Sora sample")
    if not 0 < args.lr < 1 or not 0 <= args.muon < 1 or args.warmup < 1 or len(args.arms) != len(set(args.arms)):
        raise ValueError("Check rates, warmup and unique arms")
    tr, va = (read_rows(args.data, meta, k) for k in ("train", "valid"))
    device = torch.device(args.device)
    order_seed = args.seed if args.order_seed is None else args.order_seed
    order, held = indices(len(tr), len(va), order_seed, args.steps, args.batch, args.offset, args.rows)
    train = torch.as_tensor(tr[order], dtype=torch.long, device=device)
    valid = torch.as_tensor(va[held], dtype=torch.long, device=device)
    cfg = dict(
        seed=args.seed,
        order_seed=order_seed,
        order=checksum(order),
        validation=checksum(held),
        steps=args.steps,
        batch=args.batch,
        offset=args.offset,
        rows=args.rows,
        targets=order.size * 256,
        lr=args.lr,
        muon=args.muon,
        warmup=args.warmup,
        config=asdict(profile.config),
        hashes=hashes,
        torch=str(torch.__version__),
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        backend=backend_for(device, "auto"),
        precision=str(precision(device)),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    for arm in args.arms:
        torch.manual_seed(args.seed)
        base = profile.build().to(device)
        kernel = {
            "math": SDPBackend.MATH,
            "efficient": SDPBackend.EFFICIENT_ATTENTION,
            "flash": SDPBackend.FLASH_ATTENTION,
        }[cfg["backend"]]
        with sdpa_kernel(kernel):
            record = fit(base, arm, train, valid, cfg)
        if args.save:
            path = args.output / (arm + ".pt")
            save_atomic(path, dict(settings=cfg, arm=arm, model=base.state_dict()))
            with path.open("rb") as f:
                record["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
        atomic_json(args.output / (arm + ".json"), dict(settings=cfg, arm=arm, **record))
        del base


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    p.add_argument("--arms", nargs="+", choices=POLICIES, default=list(POLICIES))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for key, default in dict(seed=1337, order_seed=None, steps=128, batch=16, offset=1920, rows=64, warmup=16).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    p.add_argument("--lr", type=float, default=0.0008)
    p.add_argument("--muon", type=float, default=0.01)
    p.add_argument("--save", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
