"""Compare replacement of pilot-source windows with filtered English text."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from haru.aux_train import inputs
from haru.joint_trial import fit, make_arm
from haru.mix_trial import checksum
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, save_atomic, verify_sample

ARMS = ("half", "fresh")
VARIANTS = {
    "stronger_decay": dict(weight_decay=0.1),
    "dropout": dict(dropout=0.05),
    "early_ramp": dict(decay_after=8),
    "late_ramp": dict(decay_after=24),
}


def sources(args):
    reference = Path(__file__).resolve().parents[1] / "results/corpus/sora-extra.json"
    pinned = json.loads(reference.read_bytes())
    roots = (args.education, args.recent)
    if digest(args.data / "manifest.json") != pinned["excluded_pilot"]:
        raise ValueError("Use the original filtered pilot")
    records = {}
    for name, root, expected in zip(("education", "june"), roots, pinned["sources"], strict=True):
        path = root / "manifest.json"
        if digest(path) != expected:
            raise ValueError("The source manifest changed")
        meta = json.loads(path.read_bytes())
        if verify_sample(root, meta) != meta["sha256"]:
            raise ValueError("The source files changed")
        records[name] = (root, meta)
    return records, pinned["sources"]


def plan(seed, original, education_size, june_size):
    if original.shape != (48, 2) or len(np.unique(original)) != original.size:
        raise ValueError("Need 96 distinct pilot-source rows in 48 batches")
    rng = np.random.default_rng(seed + 702)
    # Each column represents one replacement per update and has the same source mix.
    june = np.zeros((48, 2), dtype=bool)
    for column in range(2):
        june[rng.choice(48, 5, replace=False), column] = True
    extra = np.empty_like(original)
    extra[june] = rng.choice(june_size, 10, replace=False)
    extra[~june] = rng.choice(education_size, 86, replace=False)
    pilot = np.stack((np.zeros_like(original), original), axis=-1)
    fresh = np.stack((1 + june.astype(np.int64), extra), axis=-1)
    half = pilot.copy()
    half[:, 1] = fresh[:, 1]
    return dict(dense=pilot, half=half, fresh=fresh)


def materialize(tables, schedule):
    source, indices = schedule.reshape(-1, 2).T
    if np.any(source < 0) or np.any(source >= len(tables)) or np.any(indices < 0):
        raise ValueError("Invalid source or row")
    rows = np.empty((len(indices), tables[0].shape[1]), dtype=tables[0].dtype)
    for k, table in enumerate(tables):
        mask = source == k
        rows[mask] = table[indices[mask]]
    if len(np.unique(rows, axis=0)) != len(rows) or (rows == 0).any():
        raise ValueError("Repeated or padded training window")
    return rows


def prepare(args):
    base, meta, original, record = inputs(args)
    settings = record["settings"]
    if torch.get_num_threads() != settings["threads"]:
        raise ValueError("Match the dense CPU thread count")
    extra, hashes = sources(args)
    tables = [read_rows(args.data, meta, "train")]
    tables.extend(read_rows(root, m, "train") for root, m in extra.values())
    schedules = plan(settings["seed"], original, len(tables[1]), len(tables[2]))
    context = dict(settings=settings, sources=hashes, control=digest(args.control / "train.json"))
    return base, meta, record, extra, tables, schedules, context


def fit_variant(model, rows, order, lr, *, dropout=0.0, **optimizer):
    # Apply dropout to the normalized hidden states only while fitting.
    norm = model.norm
    if dropout:
        model.norm = torch.nn.Sequential(norm, torch.nn.Dropout(dropout))
    try:
        return fit(model, rows, order, lr, **optimizer)
    finally:
        if dropout:
            model.norm = norm


def train(base, context, tables, schedule, folder, name):
    settings = context["settings"]
    if folder.exists():
        raise FileExistsError(folder)
    rows = materialize(tables, schedule)
    model = make_arm(base, "dense", settings["seed"])
    order = np.arange(len(rows)).reshape(settings["steps"], settings["batch"])
    print(settings["seed"], name, flush=True)
    options = VARIANTS.get(name, {})
    losses = fit_variant(model, rows, order, settings["base_lr"], **options)
    if not all(map(math.isfinite, losses)):
        raise ValueError("Non-finite training loss")
    folder.mkdir(parents=True, exist_ok=False)
    info = dict(**context, arm=name, schedule=checksum(schedule))
    if options:
        info["options"] = options
    path = folder / "model.pt"
    save_atomic(path, dict(info=info, model=model.state_dict()))
    atomic_json(folder / "train.json", dict(info=info, losses=losses, sha256=digest(path)))


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for key in ("base", "control", "data", "education", "recent", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    return p


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--arms", choices=(*ARMS, *VARIANTS), nargs="+", default=ARMS)
    args = p.parse_args()
    base, _, _, _, tables, schedules, context = prepare(args)
    for arm in args.arms:
        schedule = schedules["half" if arm in VARIANTS else arm]
        train(base, context, tables, schedule, args.output / arm, arm)
