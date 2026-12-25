"""Extend the original and half mixes without resetting the optimizer between checks."""

import json
import math

import numpy as np
import torch

from haru.fresh_repeat import repeat_plan
from haru.fresh_trial import materialize, parser, prepare
from haru.joint_trial import fit, make_arm
from haru.mix_trial import checksum
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import save_atomic

STEPS = (48, 96, 192)
ARMS = ("dense", "half")


def schedules(identity, sizes, first):
    seed = identity["seed"]
    # The second short draw ended at offset 7,776 of the unused pilot suffix.
    unused = unused_rows(identity, sizes[0], 7776 + 2 * STEPS[-1])
    second = repeat_plan(seed, unused[7680:7776].reshape(48, 2), sizes[1:], first)
    original = unused[7776:].reshape(-1, 2)
    dense = np.stack((np.zeros_like(original), original), axis=-1)
    half = dense.copy()
    rng = np.random.default_rng(seed + 19000)
    # Each group of 48 updates replaces one window per pair with 43 education and five web windows.
    sources = np.tile(np.array([1] * 43 + [2] * 5), (4, 1))
    for group in sources:
        rng.shuffle(group)
    half[:, 1, 0] = sources.ravel()
    old = np.concatenate([draw["fresh"].reshape(-1, 2) for draw in (first, second)])
    for key, size in enumerate(sizes[1:], 1):
        eligible = np.setdiff1d(np.arange(size), old[old[:, 0] == key, 1])
        mask = half[:, 1, 0] == key
        half[mask, 1, 1] = rng.choice(eligible, int(mask.sum()), replace=False)
    return dict(dense=dense, half=half)


def setup(args):
    base, meta, _, extra, tables, first, context = prepare(args)
    identity = torch.load(args.base, map_location="cpu", weights_only=True)["identity"]
    plans = schedules(identity, [len(t) for t in tables], first)
    settings = dict(context["settings"], steps=STEPS[-1], targets=STEPS[-1] * 512, plan="long_mix")
    settings.pop("order")
    settings.pop("reader_lr")
    settings.update(weight_decay=0.01, betas=[0.9, 0.95], clip=1.0)
    return base, meta, extra, tables, plans, dict(settings=settings, sources=context["sources"])


def train(base, rows, folder, info):
    settings = info["settings"]
    model = make_arm(base, "dense", settings["seed"])
    folder.mkdir(parents=True, exist_ok=False)
    hashes = {}

    def save(step, current):
        if step in STEPS:
            path = folder / f"step-{step}.pt"
            save_atomic(path, dict(model=current.state_dict(), info=info, step=step))
            hashes[str(step)] = digest(path)

    order = np.arange(len(rows)).reshape(settings["steps"], settings["batch"])
    losses = fit(model, rows, order, settings["base_lr"], after_update=save)
    if not all(map(math.isfinite, losses)):
        raise ValueError("Training loss is not finite")
    atomic_json(folder / "train.json", dict(info=info, checkpoints=hashes, losses=losses))


def load(folder, expected, step, model):
    record = json.loads((folder / "train.json").read_bytes())
    path = folder / f"step-{step}.pt"
    if (
        step not in STEPS
        or record["info"] != expected
        or digest(path) != record["checkpoints"][str(step)]
        or len(record["losses"]) != STEPS[-1]
        or not all(map(math.isfinite, record["losses"]))
    ):
        raise ValueError("Use the matching long run and checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["info"] != expected or state["step"] != step:
        raise ValueError("Wrong step or training context")
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = p.parse_args()
    base, _, _, tables, plans, context = setup(args)
    for name in args.arms:
        info = dict(**context, arm=name, schedule=checksum(plans[name]))
        print(info["settings"]["seed"], name, flush=True)
        train(base, materialize(tables, plans[name]), args.output / name, info)
