"""Run a scratch peer comparison against the saved matched dense training run."""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from haru.architecture.peer import Peer
from haru.architecture.teaching import training_loss
from haru.joint_trial import PLANS, training_order
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, save_atomic


def verify_control(root, identity, binding, order, *, plan="scratch"):
    report = json.loads((root / "train.json").read_bytes())
    settings = report["settings"]
    _, steps, lr = PLANS[plan]
    expected = dict(
        binding=binding,
        seed=identity["seed"],
        order=checksum(order),
        plan=plan,
        steps=steps,
        batch=2,
        targets=steps * 2 * 256,
        base_lr=lr,
        warmup=8,
        torch=str(torch.__version__),
    )
    if any(settings.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Use the original matching {plan} run")
    control = report["results"]["dense"]
    if digest(root / "dense.pt") != control["sha256"] or len(control["losses"]) != steps:
        raise ValueError("Dense control changed")
    return report


def inputs(args):
    profile = load_profile("sora")
    pilot, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    del pilot
    meta = load_sample(profile, args.data, identity)
    if meta["length"] != 256:
        raise ValueError("Use the original English pilot windows")
    order = training_order(identity, meta["train"]["windows"], "scratch")
    report = verify_control(args.control, identity, binding, order)
    return profile, meta, order, report


def train(base, peer, windows, lr, reference, *, focus):
    if not len(windows) or len(windows) % 4:
        raise ValueError("Train in complete four-depth cycles")
    optimizer = torch.optim.AdamW([*base.parameters(), *peer.parameters()], lr=lr, betas=(0.9, 0.95), foreach=False)
    history = []
    start = time.perf_counter()
    for i, batch in enumerate(windows):
        depth = (1, 2, 4, 8)[i % 4]
        optimizer.param_groups[0]["lr"] = lr * min(1, (i + 1) / 8)
        optimizer.zero_grad(set_to_none=True)
        total, draft, advice = training_loss(base, peer, batch, depth, focus=focus)
        if i == 0 and not math.isclose(draft.item(), reference, abs_tol=2e-5):
            raise ValueError("Initial prediction loss differs from the dense control")
        total.backward()
        torch.nn.utils.clip_grad_norm_([*base.parameters(), *peer.parameters()], 1, error_if_nonfinite=True)
        optimizer.step()
        history.append((depth, draft.item(), advice.item()))
        if (i + 1) % 12 == 0:
            print(i + 1, round(draft.item(), 5), round(time.perf_counter() - start, 1), flush=True)
    return history


def run(args):
    folder = args.output / args.arm
    if folder.exists():
        raise FileExistsError(folder)
    profile, meta, order, report = inputs(args)
    settings = report["settings"]
    torch.manual_seed(settings["seed"])
    base = profile.build()
    peer = Peer(base)
    rows = read_rows(args.data, meta, "train")
    windows = torch.tensor(rows[order], dtype=torch.long)
    history = train(
        base, peer, windows, settings["base_lr"], report["results"]["dense"]["losses"][0], focus=args.arm == "focus"
    )
    folder.mkdir(parents=True, exist_ok=False)
    params = sum(p.numel() for model in (base, peer) for p in model.parameters())
    info = dict(
        arm=args.arm,
        seed=settings["seed"],
        control=digest(args.control / "train.json"),
        order=settings["order"],
        targets=settings["targets"],
        parameters=params,
        threads=torch.get_num_threads(),
    )
    path = folder / "model.pt"
    save_atomic(path, dict(info=info, base=base.state_dict(), peer=peer.state_dict()))
    atomic_json(folder / "train.json", dict(info=info, sha256=digest(path), history=history))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "control", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--arm", choices=("focus", "uniform"), required=True)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
