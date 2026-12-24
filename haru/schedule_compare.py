"""Validate a matched schedule experiment and compare paired validation windows."""

import argparse
import json
from pathlib import Path

import numpy as np

from haru.runtime import atomic_json


def paired(values, baseline):
    diff = np.asarray(values, dtype=np.float64) - baseline
    if diff.ndim != 1 or len(diff) < 2 or not np.isfinite(diff).all():
        raise ValueError("Use at least two finite paired windows")
    return dict(
        delta_nll=float(diff.mean()),
        paired_se=float(diff.std(ddof=1) / np.sqrt(len(diff))),
        better=int((diff < 0).sum()),
    )


def summarize(records):
    control = records["dense"]
    cfg = control["settings"]
    steps = cfg["steps"]
    keys = [str(k) for k in sorted({steps // 4, steps // 2, steps} - {0})]
    result = {}
    for arm, entry in records.items():
        if entry["settings"] != cfg or entry["arm"] != arm or entry["initial_loss"] != control["initial_loss"]:
            raise ValueError("Mismatched identity, order or starting prediction")
        if set(entry["checkpoints"]) != set(keys):
            raise ValueError("Missing evaluation checkpoint")
        history = {}
        for k in keys:
            score = entry["checkpoints"][k]
            ref = control["checkpoints"][k]
            rows = score["rows"]
            if (
                len(rows) != cfg["rows"]
                or not 0 <= score["correct"] <= len(rows) * 256
                or abs(np.mean(rows) - score["nll"]) > 1e-7
            ):
                raise ValueError("Invalid evaluation record")
            history[k] = dict(
                nll=score["nll"],
                correct=score["correct"],
                net=score["correct"] - ref["correct"],
                **paired(rows, ref["rows"]),
            )
        result[arm] = history
    return dict(settings=cfg, results=result)


def read_trial(root):
    paths = sorted(root.glob("*.json"))
    entries = {path.stem: json.loads(path.read_bytes()) for path in paths}
    if "dense" not in entries:
        raise ValueError("The dense control is missing")
    return summarize(entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    atomic_json(args.output, read_trial(args.root))
