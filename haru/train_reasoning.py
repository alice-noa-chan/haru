"""Fit a separate review module without changing the dense weights."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.reasoning import EFFORTS, PATHS, ReasoningDecoder
from haru.profiles import PILOTS, load_profile
from haru.reasoning_io import load_base, load_sample
from haru.story_batches import trim_right
from haru.v4_pilot import read_rows, save_atomic

SCHEDULE = tuple((path, effort) for path in PATHS for effort, steps in EFFORTS.items() if steps)


def unused_rows(identity, size, count):
    # Replay the dense pilot's shuffle and skip every row reserved by that run.
    order = np.random.default_rng(identity["seed"]).permutation(size)
    offset = identity["batch"] * identity["updates"]
    checksum = hashlib.sha256(order[:offset].astype("<i8").tobytes()).hexdigest()
    if checksum != identity["order"] or not 0 < offset <= size - count or count < 1:
        raise ValueError("Cannot verify enough unused rows from the original shuffle")
    return order[offset : offset + count]


def review_loss(result, targets, pad):
    mask = targets != pad
    if not mask.any():
        raise ValueError("At least one target is required")

    def nll(logits):
        return F.cross_entropy(logits[mask].float(), targets[mask], reduction="none")

    after = nll(result.logits)
    candidate = nll(result.candidate)
    # Compare the last full correction to the state immediately before it.
    # Only the training loss sees the next token.
    benefit = (nll(result.before) - candidate).detach()
    gate = F.binary_cross_entropy_with_logits(result.gate_logits[mask].float(), (40 * benefit).sigmoid())
    return after.mean() + 0.25 * candidate.mean() + 0.05 * gate


def review_rows(identity, size, count, seed, replay):
    if not replay:
        return unused_rows(identity, size, count)
    order = np.random.default_rng(identity["seed"]).permutation(size)
    used = identity["batch"] * identity["updates"]
    seen = order[:used]
    if not 0 < count <= used <= size or hashlib.sha256(seen.astype("<i8").tobytes()).hexdigest() != identity["order"]:
        raise ValueError("Cannot verify the training rows for replay")
    return np.random.default_rng(seed).choice(seen, count, replace=False)


def parent_shuffle(identity, parent):
    """Bind replay to the same first pass used by the original reviewer."""
    origin = identity.get("continuation")
    if not origin:
        raise ValueError("Parent replay requires a continued checkpoint")
    with parent.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != origin["parent_sha256"]:
            raise ValueError("Wrong parent checkpoint for replay")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="meta", weights_only=True)
    source = checkpoint["identity"]
    if (
        source["updates"] != origin["previous_updates"]
        or checkpoint["completed"] != source["updates"]
        or "continuation" in source
        or any(source[k] != identity[k] for k in ("config", "hashes", "batch", "product"))
    ):
        raise ValueError("Parent training identity differs")
    return source


def train(args):
    if args.updates < 1 or args.updates % len(SCHEDULE) or args.batch < 1 or not 0 < args.lr < 1:
        raise ValueError("Use complete 12-update cycles, a positive batch and a learning rate below one")
    torch.manual_seed(args.seed)
    profile = load_profile(args.profile)
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    rows = read_rows(args.data, meta, "train")
    replay = getattr(args, "replay_train", False)
    parent = getattr(args, "replay_parent", None)
    if parent is not None:
        if not replay:
            raise ValueError("Use --replay-train with --replay-parent")
        identity = parent_shuffle(identity, parent)
    order = review_rows(identity, len(rows), args.updates * args.batch, args.seed, replay)
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16
    model = ReasoningDecoder(base, parameter_limit=profile.parameter_limit).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=cuda)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and dtype == torch.float16, init_scale=1024)
    pad = meta.get("pad_id", -100)
    tokens = 0
    for step, indices in enumerate(order.reshape(-1, args.batch)):
        path, effort = SCHEDULE[step % len(SCHEDULE)]
        sample = rows[indices]
        if pad == 0:
            sample = trim_right(sample, (sample[:, 1:] != 0).sum(1))
        batch = torch.as_tensor(sample.astype(np.int64), device=device)
        targets = batch[:, 1:]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=dtype, enabled=cuda):
            result = model(batch[:, :-1], path=path, effort=effort, inspect=True)
            loss = review_loss(result, targets, pad)
        if not math.isfinite(loss.item()):
            raise ValueError("Non-finite review loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        scaler.step(optimizer)
        scaler.update()
        tokens += int((targets != pad).sum())
    settings = dict(seed=args.seed, updates=args.updates, batch=args.batch, lr=args.lr, tokens=tokens)
    settings["source"] = "replayed_train" if replay else "unused_train"
    if parent is not None:
        settings["parent_order"] = identity["order"]
    settings["indices_sha256"] = hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
    save_atomic(
        args.output / "review.pt",
        dict(binding=binding, training=settings, review=model.hunsu.state_dict(), phase=model.phase.detach()),
    )
    print(profile.name, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=(*PILOTS, "haru_large"), required=True)
    parser.add_argument("--replay-train", action="store_true", help="Sample verified training rows after a full run")
    parser.add_argument(
        "--replay-parent", type=Path, help="Use the verified parent shuffle for a matched continuation comparison"
    )
    for name in ("base", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=0.0005)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
