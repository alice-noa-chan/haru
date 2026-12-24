"""Check both rates in FP32 on the same additional Sora validation windows."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from haru.frequency_probe import buckets, holdout, measure
from haru.profiles import SORA_PILOT, load_profile
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.schedule_trial import checksum
from haru.v4_pilot import read_rows, verify_sample


def additional_rows(size, plan, count=512):
    # Skip the main validation set, all earlier schedule slices and both topic probes.
    order = np.random.default_rng(671).permutation(size)
    used = set(holdout(size, plan))
    used.update(i for ids in plan["validation"].values() for i in ids)
    ids = [int(i) for i in order[2688:] if i >= 1024 and i not in used][:count]
    if len(ids) != count or count < 2:
        raise ValueError("Too few additional validation windows")
    return ids


def score(path, tokens, labels):
    state = torch.load(path, map_location="cpu", weights_only=True)
    profile = load_profile("sora")
    cfg = state["identity"]
    if cfg["config"] != asdict(profile.config) or cfg["hashes"] != SORA_PILOT:
        raise ValueError("Expected the original Sora dimensions and filtered sample")
    model = profile.build().eval()
    model.load_state_dict(state["model"])
    return dict(
        model=digest(path),
        seed=cfg["seed"],
        rate=cfg["lr"],
        step=state["completed"],
        order=cfg["order"],
        groups=measure(model, tokens, labels),
    )


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    meta = json.loads((args.data / "manifest.json").read_bytes())
    if verify_sample(args.data, meta) != SORA_PILOT:
        raise ValueError("Use the filtered Sora sample")
    train, valid = (read_rows(args.data, meta, k) for k in ("train", "valid"))
    rows = additional_rows(len(valid), json.loads(args.plan.read_bytes()))
    labels = buckets(train, meta["vocab"])
    result = score(args.model, torch.as_tensor(valid[rows], dtype=torch.long), labels)
    atomic_json(args.output, dict(validation=checksum(rows), labels=checksum(labels.numpy()), **result))
    print(result["seed"], result["rate"], result["step"], result["groups"]["all"]["nll"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "data", "plan", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
