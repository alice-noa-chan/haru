"""Verify an interrupted Sora pilot against an uninterrupted run in separate processes."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

from haru.runtime import atomic_json


def compare(full, resumed):
    if full["identity"] != resumed["identity"] or full["completed"] != resumed["completed"]:
        raise ValueError("The training schedules or final steps differ")
    a, b = full["model"], resumed["model"]
    if set(a) != set(b) or not a:
        raise ValueError("The checkpoint keys differ")
    changed = []
    max_error = 0.0
    for key, tensor in a.items():
        if tensor.shape != b[key].shape or tensor.dtype != b[key].dtype:
            raise ValueError("The tensor metadata differ")
        if not torch.isfinite(tensor).all() or not torch.isfinite(b[key]).all():
            raise ValueError("Non-finite checkpoint")
        if not torch.equal(tensor, b[key]):
            changed.append(key)
            max_error = max(max_error, float((tensor - b[key]).abs().max()))
    return dict(tensors=len(a), changed=changed, max_error=max_error)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    common = [
        sys.executable,
        "-m",
        "haru.v4_pilot",
        "--profile",
        "sora",
        "--data",
        str(args.data),
        "--device",
        args.device,
        "--seed",
        "1337",
        "--batch",
        "64",
        "--updates",
        "8",
        "--eval-rows",
        "64",
        "--warmup",
        "40",
        "--muon-lr",
        "0.01",
        "--lr",
        "0.0008",
    ]

    def call(folder, *flags):
        subprocess.run([*common, "--output", str(args.output / folder), *flags], check=True)

    def read(name):
        return torch.load(args.output / name, map_location="cpu", weights_only=True)

    call("full")
    call("split", "--stop-after", "4")
    partial = read("split/resume.pt")
    if (
        partial["completed"] != 4
        or len(partial["optimizers"]) != 2
        or (args.device == "cuda" and partial["identity"]["precision"] == "torch.float16" and not partial["scaler"])
    ):
        raise ValueError("The training state is incomplete")
    del partial
    call("split", "--resume")
    full, resumed = read("full/model.pt"), read("split/model.pt")
    report = compare(full, resumed)
    report.update(identity=full["identity"], completed=full["completed"], interrupted_at=4)
    for name in ("full", "split"):
        info = json.loads((args.output / name / "report.json").read_bytes())
        report[name] = {k: info[k] for k in ("initial_nll", "final_nll", "parameters", "tokens", "device")}
    atomic_json(args.output / "audit.json", report)
    if report["changed"] or report["full"] != report["split"] or report["completed"] != 8:
        raise RuntimeError("The resumed model differs. Check audit.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(p.parse_args())
