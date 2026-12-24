"""Measure the immediate effect of an AdamW rate change on a local CPU."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.profiles import load_profile
from haru.reasoning_io import digest, load_sample
from haru.runtime import atomic_json
from haru.schedule_compare import paired
from haru.schedule_trial import checksum, measure
from haru.v4_pilot import read_rows


def restore(model, state, rate):
    model.load_state_dict(state["model"])
    matrices = [p for p in model.parameters() if p.ndim == 2 and p is not model.embedding.weight]
    other = [p for p in model.parameters() if p.ndim != 2 or p is model.embedding.weight]
    opts = [torch.optim.Muon(matrices), torch.optim.AdamW(other)]
    for opt, saved in zip(opts, state["optimizers"], strict=True):
        opt.load_state_dict(saved)
    # Replace the CUDA implementation with the normal CPU kernel in both arms.
    for group in opts[-1].param_groups:
        group.update(lr=rate, fused=False)
    return opts


def trial(model, state, train, valid, rate):
    opts = restore(model, state, rate)
    scores = {}
    for step, rows in enumerate(train, 1):
        model.zero_grad(set_to_none=True)
        # Accumulate four rows at a time to bound the size of the output tensor.
        for x in rows.split(4):
            pred = model(x[:, :-1])
            loss = F.cross_entropy(pred.flatten(0, 1), x[:, 1:].flatten())
            (loss * (len(x) / len(rows))).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        for opt in opts:
            opt.step()
        if step in (1, len(train) // 2, len(train)):
            scores[str(step)] = measure(model, valid, 4)
            print(rate, step, scores[str(step)]["nll"], flush=True)
    return scores


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    state = torch.load(args.start, weights_only=True, map_location="cpu")
    profile = load_profile("sora")
    cfg = state["identity"]
    meta = load_sample(profile, args.data, cfg)
    rows = read_rows(args.data, meta, "train")
    order = np.random.default_rng(cfg["seed"]).permutation(len(rows))[: cfg["batch"] * cfg["updates"]]
    if (
        state["completed"] != 1280
        or cfg["lr"] != 0.0012
        or cfg["batch"] != 64
        or cfg["muon_lr"] != 0.01
        or checksum(order) != cfg["order"]
        or "switch_after" in cfg
    ):
        raise ValueError("Expected the unchanged higher-rate pilot at step 1280")
    indices = order.reshape(-1, 64)[1280:1288]
    train = torch.as_tensor(rows[indices], dtype=torch.long)
    valid = torch.as_tensor(read_rows(args.data, meta, "valid")[:128].copy(), dtype=torch.long)
    model = profile.build()
    # Optimizer buffers change in place. Reload the original file before each arm.
    control = trial(model, state, train, valid, 0.0012)
    state = torch.load(args.start, weights_only=True, map_location="cpu")
    switched = trial(model, state, train, valid, 0.0008)
    changes = {step: paired(row["rows"], control[step]["rows"]) for step, row in switched.items()}
    atomic_json(
        args.output,
        dict(
            seed=cfg["seed"],
            start=digest(args.start),
            order=checksum(indices),
            torch=str(torch.__version__),
            control=control,
            switched=switched,
            changes=changes,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("start", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
