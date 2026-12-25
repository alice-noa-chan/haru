"""Verify and pair the original and follow-up width experiments."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

from checks.peri_scaling import PROXY, RATES, SEEDS
from haru.runtime import atomic_json


def summarize(first, follow):
    keys = ("targets_per_run", "tokenizer", "shapes_only", "unit")
    if any(first[key] != follow[key] for key in keys):
        raise ValueError("Different token budgets, tokenizers, shapes or metrics")
    result = {key: first[key] for key in keys}
    streams, records = {}, {}
    variants = ("Decoder", "PeriDecoder")
    for run in first["runs"] + follow["runs"]:
        key = (run["width"], run["rate"], run["variant"], run["seed"])
        if key in records:
            raise ValueError("Duplicate run")
        if run["stream"] != streams.setdefault(run["seed"], run["stream"]):
            raise ValueError("Changed token stream for the same seed")
        if "failure" not in run:
            if run["curve"][-1]["step"] * 128 != result["targets_per_run"]:
                raise ValueError("Run stopped early")
            if not all(math.isfinite(step["mean"]) for step in run["curve"]):
                raise ValueError("Unmarked nonfinite loss")
        records[key] = run
    grid = {PROXY.width: (*RATES, 0.0032, 0.0064), 2 * PROXY.width: RATES, 3 * PROXY.width: RATES}
    expected = {(w, r, v, s) for w, rates in grid.items() for r in rates for v in variants for s in SEEDS}
    if set(records) != expected:
        raise ValueError("Incomplete or unexpected sweep")
    rows = []
    for width, rates in grid.items():
        for rate in rates:
            entry = dict(width=width, rate=rate)
            for variant in variants:
                runs = [records[width, rate, variant, seed] for seed in SEEDS]
                failures = [r["seed"] for r in runs if "failure" in r]
                if failures:
                    entry[variant] = dict(failed_seeds=failures)
                    continue
                final = [r["curve"][-1]["mean"] for r in runs]
                entry[variant] = dict(
                    parameters=runs[0]["parameters"],
                    final=final,
                    mean=mean(final),
                    midpoint=mean(r["curve"][0]["mean"] for r in runs),
                    clipped_steps=sum(r["clipped"] for r in runs),
                    max_grad_norm=max(r["max_gradient"] for r in runs),
                )
            rows.append(entry)
    result.update(seeds=list(SEEDS), streams=streams, runs=len(records), results=rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("follow", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new summary path")
    summary = summarize(json.loads(args.trial.read_bytes()), json.loads(args.follow.read_bytes()))
    atomic_json(args.output, summary)
    for row in summary["results"]:
        print(row["width"], row["rate"], row["Decoder"].get("mean"), row["PeriDecoder"].get("mean"))


if __name__ == "__main__":
    main()
