"""Compare exported dense Sora models by target frequency on separate windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.pilot_transfer import load_export
from haru.profiles import SORA_PILOT
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.schedule_trial import checksum
from haru.v4_pilot import read_rows, verify_sample


def buckets(train, vocab):
    counts = np.zeros(vocab, dtype=np.int64)
    for i in range(0, len(train), 4096):
        counts += np.bincount(train[i : i + 4096, 1:].ravel(), minlength=vocab)
    order = np.argsort(-counts, kind="stable")
    labels = np.full(vocab, 2)
    labels[order[:2048]] = 1
    labels[order[:512]] = 0
    return torch.from_numpy(labels)


def holdout(size, plan):
    order = np.random.default_rng(671).permutation(size)
    excluded = {i for ids in plan["validation"].values() for i in ids}
    rows = [int(i) for i in order[2688:] if i not in excluded][:128]
    if len(rows) != 128:
        raise ValueError("Need 128 additional rows")
    return rows


@torch.inference_mode()
def measure(model, tokens, labels):
    losses = []
    hits = []
    for x in tokens.split(4):
        y = x[:, 1:]
        logits = model(x[:, :-1])
        losses.append(F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").reshape_as(y))
        hits.append(logits.argmax(-1) == y)
    groups = labels[tokens[:, 1:]]
    loss = torch.cat(losses).double()
    correct = torch.cat(hits)
    if not torch.isfinite(loss).all():
        raise ValueError("Non-finite token loss")
    result = {}
    for i, key in enumerate(("common", "middle", "tail", "all")):
        mask = groups == i if key != "all" else torch.ones_like(correct)
        if not mask.any():
            raise ValueError("Empty token group")
        result[key] = dict(
            count=int(mask.sum()),
            correct=int(correct[mask].sum()),
            nll=float(loss[mask].mean()),
            row_losses=(loss * mask).sum(1).tolist(),
            row_counts=mask.sum(1).tolist(),
        )
    return result


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    meta = json.loads((args.data / "manifest.json").read_bytes())
    if verify_sample(args.data, meta) != SORA_PILOT:
        raise ValueError("Use the verified Sora pilot sample")
    train, valid = (read_rows(args.data, meta, k) for k in ("train", "valid"))
    labels = buckets(train, meta["vocab"])
    plan = json.loads(args.plan.read_bytes())
    indices = holdout(len(valid), plan)
    tokens = torch.as_tensor(valid[indices], dtype=torch.long)
    results = {}
    for path in args.models:
        model = load_export(path, SORA_PILOT["tokenizer.json"])
        key = path.parent.name + "-" + path.stem
        if key in results:
            raise ValueError("Use different model names")
        results[key] = dict(sha256=digest(path), groups=measure(model, tokens, labels))
        print(key, [round(m["nll"], 6) for m in results[key]["groups"].values()], flush=True)
    atomic_json(args.output, dict(validation=checksum(indices), labels=checksum(labels.numpy()), results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    for k in ("data", "plan", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(p.parse_args())
