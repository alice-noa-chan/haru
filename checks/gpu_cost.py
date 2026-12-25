"""Compare observed rental rates and measured time, keeping host details private."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from haru.runtime import atomic_json

PROFILES = ("haru", "haru_large")


def combine(records, lengths):
    measurements = []
    bindings = {}
    for record in records:
        if record.get("destroyed") is not True or record["verification"] != "verified":
            raise ValueError("Confirm instance cleanup before reporting")
        rate = record["dph_total"]
        timing = record["timing"]
        if not 0 < rate <= 3 or timing["steps"] != 256 or timing["batch"] != 64 or timing["warmup_excluded"] != 64:
            raise ValueError("Check price or schedule")
        if timing["torch"] != "2.12.1+cu130":
            raise ValueError("Unexpected PyTorch build")
        row = dict(
            offer_gpu=record["gpu_name"],
            gpu=timing["gpu"],
            rate_usd_per_hour=rate,
            ready_seconds=record["ready_seconds"],
            session_seconds=record["closed"] - record["started"],
        )
        for name in PROFILES:
            data = timing[name].copy()
            info = lengths[name]
            if data["full_steps"] != info["full_steps"] or data["full_targets"] != info["full_targets"]:
                raise ValueError("Full schedules differ")
            # The trainer shuffles even the preselected rows before forming batches.
            order = np.random.default_rng(1337).permutation(256 * 64)
            actual = np.array(info["train"])[order].reshape(256, 64)
            if actual.reshape(4, -1).sum(1).tolist() != data["block_targets"]:
                raise ValueError("Different training lengths")
            data["selected_batch_max"] = data.pop("sampled_batch_max")
            data["timed_batch_max"] = float(actual[64:].max(1).mean())
            if bindings.setdefault(name, data["data_hash"]) != data["data_hash"]:
                raise ValueError("Synthetic data differ")
            numbers = [
                *data["block_seconds"],
                *data["extra_seconds"],
                data["projected_run_seconds"],
                data["targets_per_second"],
            ]
            if not all(math.isfinite(x) and x > 0 for x in numbers):
                raise ValueError("Invalid benchmark timing")
            data["projected_usd"] = rate * data["projected_run_seconds"] / 3600
            row[name] = data
        row["both_seconds"] = sum(row[name]["projected_run_seconds"] for name in PROFILES)
        row["both_usd"] = row["both_seconds"] * rate / 3600
        measurements.append(row)
    if not measurements:
        raise ValueError("No completed GPU runs")
    return sorted(measurements, key=lambda row: row["both_usd"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    records = [json.loads(f.read_bytes()) for f in args.folder.glob("hs*-*.json")]
    rows = combine([r for r in records if "timing" in r], json.loads((args.folder / "lengths.json").read_bytes()))
    atomic_json(args.output, dict(torch="2.12.1+cu130", batch=64, updates=256, excluded=64, measurements=rows))
    for row in rows:
        print(
            row["offer_gpu"],
            round(row["rate_usd_per_hour"], 4),
            [
                (
                    round(row[k]["targets_per_second"]),
                    round(row[k]["projected_run_seconds"] / 60, 1),
                    round(row[k]["projected_usd"], 3),
                )
                for k in PROFILES
            ],
            round(row["both_usd"], 3),
        )
