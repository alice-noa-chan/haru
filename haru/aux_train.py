"""Run matched continuation experiments with a training-only block-seven loss."""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch

from haru.architecture.auxiliary import ARMS, WEIGHT, objective
from haru.joint_trial import training_order
from haru.paired_train import verify_control
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, save_atomic

LOW_WEIGHT = "early_001"


def objective_settings(arm):
    if arm == LOW_WEIGHT:
        return "early", 0.001
    if arm not in ARMS:
        raise ValueError("Unknown auxiliary arm")
    return arm, WEIGHT


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for key in ("base", "data", "control", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    return p


def inputs(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    if meta["length"] != 256:
        raise ValueError("Need the original 256-target windows")
    order = training_order(identity, meta["train"]["windows"], "continue")
    record = verify_control(args.control, identity, binding, order, plan="continue")
    return base, meta, order, record


def train(model, batches, arm, settings, reference):
    kind, weight = objective_settings(arm)
    if len(batches) != settings["steps"] or torch.get_num_threads() != settings["threads"]:
        raise ValueError("Match the dense step and CPU thread counts")
    model.train().requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["base_lr"], betas=(0.9, 0.95))
    history = []
    for step, rows in enumerate(batches, 1):
        optimizer.param_groups[0]["lr"] = settings["base_lr"] * min(1, step / settings["warmup"])
        optimizer.zero_grad(set_to_none=True)
        main, extra = objective(model, rows, kind)
        if step == 1 and not math.isclose(main.item(), reference, rel_tol=0, abs_tol=1e-6):
            raise ValueError("Initial prediction differs from dense")
        (main + weight * extra).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append([main.item(), extra.item()])
        if step % 16 == 0:
            print(arm, step, *[round(x, 5) for x in history[-1]], flush=True)
    return history


def info(args, settings, arm):
    return dict(
        arm=arm, weight=objective_settings(arm)[1], control=digest(args.control / "train.json"), settings=settings
    )


def load_arm(args, settings, arm, base):
    folder = args.output / arm
    report = json.loads((folder / "train.json").read_bytes())
    path = folder / "model.pt"
    expected = info(args, settings, arm)
    if report["info"] != expected or report["sha256"] != digest(path):
        raise ValueError("Training record or checkpoint changed")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["info"] != expected:
        raise ValueError("Unexpected auxiliary checkpoint")
    model = copy.deepcopy(base)
    model.load_state_dict(saved["model"])
    return model.eval().requires_grad_(False)


def run(args):
    base, meta, order, record = inputs(args)
    settings = record["settings"]
    batches = torch.tensor(read_rows(args.data, meta, "train")[order], dtype=torch.long)
    for arm in args.arms:
        folder = args.output / arm
        if folder.exists():
            raise FileExistsError(folder)
        model = copy.deepcopy(base)
        print(settings["seed"], arm, flush=True)
        start = time.perf_counter()
        history = train(model, batches, arm, settings, record["results"]["dense"]["losses"][0])
        elapsed = time.perf_counter() - start
        folder.mkdir(parents=True, exist_ok=False)
        path = folder / "model.pt"
        metadata = info(args, settings, arm)
        save_atomic(path, dict(info=metadata, model=model.state_dict()))
        atomic_json(
            folder / "train.json",
            dict(
                info=metadata,
                sha256=digest(path),
                seconds=elapsed,
                history=history,
                parameters=sum(p.numel() for p in model.parameters()),
            ),
        )
        print("Saved", arm, round(elapsed, 2), flush=True)
        del model


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--arms", nargs="+", choices=(*ARMS, LOW_WEIGHT), default=ARMS)
    run(p.parse_args())
