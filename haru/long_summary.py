"""Estimate uncertainty from shared validation windows, keeping the two seed predictions paired."""

import argparse
import json
from pathlib import Path

import numpy as np


def paired_interval(groups, draws=10000):
    # The same validation row was scored under both seeds. Resample it only once per draw.
    rng = np.random.default_rng(891)
    estimates = []
    means = []
    for group in groups:
        data = np.asarray(group, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] != 2 or data.shape[1] < 2 or not np.isfinite(data).all():
            raise ValueError("Expected finite losses from two seeds per source")
        values = data.mean(axis=0)
        sample = rng.integers(len(values), size=(draws, len(values)))
        estimates.append(values[sample].mean(axis=1))
        means.append(values.mean())
    if not estimates:
        raise ValueError("Need at least one source")
    low, high = np.quantile(np.mean(estimates, axis=0), [0.025, 0.975])
    return dict(mean=float(np.mean(means)), low=float(low), high=float(high))


def summarize(reports):
    if len(reports) != 2 or reports[0]["panels"] != reports[1]["panels"]:
        raise ValueError("Use two matching panels")
    seeds = [report["training"]["dense"]["info"]["settings"]["seed"] for report in reports]
    if len(set(seeds)) != 2:
        raise ValueError("Need two different training seeds")
    result = {}
    for step in ("48", "96", "192"):
        groups = []
        sources = {}
        for name in ("pilot", "education", "june"):
            rows = [report["checks"][step]["validation"][name] for report in reports]
            changes = [row["paired_changes"] for row in rows]
            sources[name] = paired_interval([changes])
            groups.append(changes)
        result[step] = dict(sources=sources, overall=paired_interval(groups))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs=2)
    args = parser.parse_args()
    print(json.dumps(summarize([json.loads(f.read_bytes()) for f in args.reports]), indent=2))
