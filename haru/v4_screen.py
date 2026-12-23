"""Repeat the short v4 comparison and check that the reports are paired."""

import argparse
import gc
import json
import statistics
from pathlib import Path

import torch

from haru.runtime import atomic_json
from haru.v4_model import Config
from haru.v4_pilot import parser as pilot_parser
from haru.v4_pilot import run

CANDIDATES = {
    "control": Config(mode="control"),
    "hunsu": Config(mode="hunsu", steps=2),
    "edit": Config(mode="hunsu", steps=2),
    "dense": Config(),
    "loop": Config(mode="loop", steps=2),
    "wide": Config(width=384, heads=12, kv_heads=2, layers=12, ffn=864),
    "deep": Config(width=288, heads=9, kv_heads=3, layers=20, ffn=720),
    "muon": Config(),
}


INITIAL_ARMS = list(CANDIDATES)
CANDIDATES.update(
    {
        "rope": Config(full_rope=True),
        "ungated": Config(head_gate=False),
        "smear": Config(smear=True),
        "taper": Config(taper=16),
        "value": Config(value_residual=True),
        "fixed": Config(mode="hunsu", steps=2, fixed_memory=True),
        "shared": Config(mode="hunsu", steps=2, shared_review=True),
        "depth": Config(mode="hunsu", steps=2, depth_mix=True),
    }
)


def summarize(reports):
    if not reports:
        raise ValueError("No reports")
    seeds = None
    common = None
    orders = {}
    summary = {}
    for name, rows in reports.items():
        current = {r["seed"] for r in rows}
        if not current or len(current) != len(rows) or (seeds is not None and seeds != current):
            raise ValueError("Use each seed once in every arm")
        seeds = current
        for r in rows:
            run_key = [
                r[k] for k in ("tokens", "batch", "source", "validation_rows", "lr", "device", "precision", "backend")
            ]
            if common is not None and common != run_key:
                raise ValueError("Mismatched training conditions")
            common = run_key
            if orders.setdefault(r["seed"], r["order_sha256"]) != r["order_sha256"]:
                raise ValueError("Mismatched row order")
        summary[name] = {
            "nll": statistics.mean(r["final_nll"] for r in rows),
            "bypass_cost": statistics.mean(r["bypass_nll"] - r["final_nll"] for r in rows),
            "tokens_per_second": statistics.mean(r["tokens_per_second"] for r in rows),
        }
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=list(CANDIDATES), default=INITIAL_ARMS)
    p.add_argument("--seeds", type=int, nargs="+", default=[1337, 1338])
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--updates", type=int, default=256)
    p.add_argument("--eval-rows", type=int, default=1145)
    p.add_argument("--collect", action="store_true", help="Read completed reports without training")
    args = p.parse_args()
    reports = {name: [] for name in args.arms}
    for seed in args.seeds:
        for name in args.arms:
            folder = args.output / f"{name}-{seed}"
            if args.collect:
                row = json.loads((folder / "report.json").read_text(encoding="utf-8"))
            else:
                options = pilot_parser().parse_args(["--data", str(args.data), "--output", str(folder)])
                options.seed, options.batch, options.updates = seed, args.batch, args.updates
                options.eval_rows = args.eval_rows
                options.review_every = 4 if name == "edit" else 0
                options.muon_lr = 0.01 if name == "muon" else 0
                row = run(options, CANDIDATES[name])
                gc.collect()
                torch.cuda.empty_cache()
            if row["seed"] != seed:
                raise ValueError(f"Unexpected seed in {folder}")
            reports[name].append(row)
    result = summarize(reports)
    atomic_json(args.output / "comparison.json", {"summary": result, "reports": reports})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
