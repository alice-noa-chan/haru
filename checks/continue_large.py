"""Verify two more passes over the screened Large pack before optional GPU execution."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from checks.main_story import monitor, verify
from haru.story_continuation import StoryContinuation, continuation_order
from haru.v4_pilot import read_rows, run

PARENT = "131b7c2dffe7bb116b755b17c1bd4eb2b574da97504de60a680ef8e5d84f6962"
ROOT = Path("runs/haru-screened")
WEIGHTS = Path("runs/haru_large-main/best.pt")
QUESTIONS = Path("runs/scale/questions.json")


def plan(output, resume, questions):
    args, record = verify(ROOT, output, questions, resume, profile="haru_large")
    with WEIGHTS.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != PARENT:
            raise ValueError("Check the original Large weights")
    meta = json.loads((ROOT / "manifest.json").read_bytes())
    train = read_rows(ROOT, meta, "train")
    args.updates *= 2
    args.lr, args.muon_lr = 0.00024, 0.003
    args.seed, args.checkpoint_every = 1338, 2000
    order = continuation_order(len(train), args.batch, args.seed)
    counts = [record["targets"]]
    for part in np.split(order, 2):
        kept = np.zeros(len(train), dtype=bool)
        kept[part] = True
        if kept.sum() != len(part):
            raise ValueError("Duplicate row in one pass")
        counts.append(meta["train"]["tokens"] - int(np.count_nonzero(train[~kept, 1:])))
    return args, dict(
        starting_sha256=PARENT,
        hashes=record["hashes"],
        targets_per_epoch=counts,
        extra_targets=sum(counts[1:]),
        total_targets=sum(counts),
        additional_updates=args.updates,
        batch=args.batch,
        seeds=[1337, args.seed, args.seed + 1],
        warmup=args.warmup,
        lr=args.lr,
        muon_lr=args.muon_lr,
        cosine_end=args.cosine_end,
        gate="channel",
        order_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/haru_large-epoch3"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--execute", action="store_true")
    options = p.parse_args()
    questions = json.loads(QUESTIONS.read_bytes())
    args, record = plan(options.output, options.resume, questions)
    print(json.dumps(record), flush=True)
    if not options.execute:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA GPU with BF16 support")
    if shutil.disk_usage(options.output.parent).free < 8 * 2**30:
        raise RuntimeError("Allow space for recovery and model files")
    continuation = StoryContinuation(WEIGHTS, PARENT)
    if not args.resume:
        args.check_only = args.check_longest = True
        check = run(args, continuation=continuation)
        print(json.dumps(check), flush=True)
        args.check_only = args.check_longest = False
    result = run(args, on_checkpoint=monitor(options.output, questions), continuation=continuation)
    if result["tokens"] != record["extra_targets"] or result["order_sha256"] != record["order_sha256"]:
        raise RuntimeError("Executed data differs from the continuation plan")
    print(json.dumps(result["monitor"]), flush=True)


if __name__ == "__main__":
    main()
