"""Measure story padding and verify an equivalent token-weighted backward pass."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.profiles import load_profile
from haru.reasoning_io import load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows

METHODS = ("fixed", "select", "sorted")


def chunks(rows, micro, method):
    if method not in METHODS or micro < 1:
        raise ValueError("Unknown method or invalid microbatch size")
    lengths = (rows[:, 1:] != 0).sum(1)
    if not lengths.all() or not np.array_equal(rows[:, 1:] != 0, np.arange(rows.shape[1] - 1) < lengths[:, None]):
        raise ValueError("Use nonempty right-padded stories")
    if method == "sorted":
        order = np.argsort(lengths, kind="stable")
        lengths = lengths[order]
        rows = rows[order]
    for start in range(0, len(rows), micro):
        stop = start + micro
        width = rows.shape[1] - 1
        if method == "sorted":
            width = min(width, 8 * ((int(lengths[start:stop].max()) + 7) // 8))
        yield rows[start:stop, : width + 1]


def count_positions(rows, method, micro=4):
    # Sort within the original update only, preserving the optimizer's row membership.
    return sum(
        len(chunk) * (chunk.shape[1] - 1)
        for i in range(0, len(rows), 16)
        for chunk in chunks(rows[i : i + 16], micro, method)
    )


def backward(model, rows, micro, method):
    model.zero_grad(set_to_none=True)
    total = int(np.count_nonzero(rows[:, 1:]))
    loss = 0.0
    for chunk in chunks(rows, micro, method):
        batch = torch.tensor(chunk.astype(np.int64))
        labels = batch[:, 1:]
        if method == "fixed":
            logits = model(batch[:, :-1]).flatten(0, 1)
            targets = labels.flatten()
        else:
            mask = labels != 0
            logits = model(batch[:, :-1], positions=mask)
            targets = labels[mask]
        value = F.cross_entropy(logits, targets, ignore_index=0, reduction="sum") / total
        value.backward()
        loss += float(value.detach())
    return loss


def run(args):
    if args.output.exists():
        raise ValueError("Choose a fresh report path")
    profile = load_profile("haru")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    if meta.get("pad_id") != 0:
        raise ValueError("Expected padded Haru data")
    base.requires_grad_(True)
    train = read_rows(args.data, meta, "train")
    rows = train[np.random.default_rng(173).permutation(len(train))]
    report = dict(
        binding=binding,
        threads=torch.get_num_threads(),
        rows=len(rows),
        targets=int(np.count_nonzero(rows[:, 1:])),
        positions={key: count_positions(rows, key) for key in METHODS},
        sample_rows=16,
        micro=4,
        seconds={key: [] for key in METHODS},
        loss={},
        relative_gradient_error={},
    )
    sample = rows[:16]
    backward(base, sample[:4], 4, "fixed")
    for round_id in range(3):
        for method in METHODS[round_id:] + METHODS[:round_id]:
            start = time.perf_counter()
            loss = backward(base, sample, 4, method)
            report["seconds"][method].append(time.perf_counter() - start)
            if round_id == 0:
                grad = torch.cat([p.grad.flatten() for p in base.parameters()])
                if method == "fixed":
                    reference = grad
                error = float((grad - reference).norm() / reference.norm())
                report["loss"][method] = loss
                report["relative_gradient_error"][method] = error
                if not error < 1e-5 or not abs(loss - report["loss"]["fixed"]) < 1e-5:
                    raise ValueError("The new batching method changed the objective")
            print(method, round(loss, 6), round(report["seconds"][method][-1], 3), flush=True)
    atomic_json(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
