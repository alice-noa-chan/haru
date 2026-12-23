"""Run a bounded pilot on filtered data. Never launch full pretraining."""

import argparse
from dataclasses import replace
from pathlib import Path

from haru.v4_pilot import parser as pilot_parser
from haru.v4_pilot import run
from haru.v4_screen import CANDIDATES


def profile(name):
    wide = CANDIDATES["wide"]
    profiles = {
        "wide-adam": wide,
        "eleven-muon": replace(wide, layers=11, ffn=976),
        "wide-muon": wide,
        "dense-muon": CANDIDATES["dense"],
        "wide-control": replace(wide, mode="control"),
        "wide-loop": replace(wide, mode="loop", steps=2),
        "wide-hunsu": replace(wide, mode="hunsu", steps=2),
        "wide-edit": replace(wide, mode="hunsu", steps=2),
        "wide-value": replace(wide, value_residual=True),
        "wide-fixed": replace(wide, mode="hunsu", steps=2, fixed_memory=True),
    }
    if name not in profiles:
        raise ValueError(f"Unknown trial. Choose one of {list(profiles)}")
    return profiles[name]


def settings(data, output, name, seed, updates, resume):
    cfg = profile(name)
    folder = output / f"{name}-{seed}"
    args = pilot_parser().parse_args(["--data", str(data), "--output", str(folder)])
    args.seed = seed
    args.batch = 64
    args.updates = 6104
    args.checkpoint_every = 320
    args.eval_rows = 1024
    args.warmup = 40
    args.muon_lr = 0 if name == "wide-adam" else 0.01
    args.review_every = 4 if name == "wide-edit" else 0
    args.resume = resume
    if not 1 <= updates <= args.updates:
        raise ValueError("Pick an end point between 1 and 6104 updates")
    args.stop_after = updates
    return args, cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--until", type=int, default=320)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    args, cfg = settings(a.data, a.output, a.arm, a.seed, a.until, a.resume)
    print(run(args, cfg), flush=True)


if __name__ == "__main__":
    main()
