"""Compare an interrupted dense pilot with an uninterrupted run in separate processes."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from haru.profiles import DENSE_PROFILES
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


def command(args):
    small = args.small or args.profile != "sora"
    batch, updates = (2, 2) if small else (64, 8)
    flags = [
        sys.executable,
        "-m",
        "haru.v4_pilot",
        "--profile",
        args.profile,
        "--data",
        str(args.data),
        "--device",
        args.device,
        "--seed",
        "1337",
        "--batch",
        str(batch),
        "--updates",
        str(updates),
        "--eval-rows",
        str(batch),
        "--warmup",
        "2" if small else "40",
        "--muon-lr",
        "0.01",
        "--lr",
        "0.0008",
    ]
    if small:
        flags.extend(["--microbatch", "1", "--loss-chunk", "64", "--checkpoint-blocks"])
    return flags, updates


def run(args):
    common, updates = command(args)
    middle = updates // 2
    args.output.mkdir(parents=True, exist_ok=False)

    def call(folder, *flags):
        start = time.perf_counter()
        subprocess.run([*common, "--output", str(args.output / folder), *flags], check=True)
        return time.perf_counter() - start

    def read(name):
        return torch.load(args.output / name, map_location="cpu", weights_only=True)

    seconds = dict(full=call("full"), before_stop=call("split", "--stop-after", str(middle)))
    partial = read("split/resume.pt")
    if (
        partial["completed"] != middle
        or len(partial["optimizers"]) != 2
        or any(not opt["state"] for opt in partial["optimizers"])
        or (args.device == "cuda" and partial["identity"]["precision"] == "torch.float16" and not partial["scaler"])
    ):
        raise ValueError("The training state is incomplete")
    identity = partial["identity"]
    peaks = {"before_stop": partial["peak_allocated_bytes"]}
    del partial
    seconds["after_restart"] = call("split", "--resume")
    full, resumed = read("full/model.pt"), read("split/model.pt")
    if identity != full["identity"] or identity["updates"] != updates:
        raise ValueError("The intermediate and final checkpoints use different schedules")
    report = compare(full, resumed)
    report.update(
        identity=identity,
        completed=full["completed"],
        interrupted_at=middle,
        process_seconds=seconds,
        resume_bytes=(args.output / "split/resume.pt").stat().st_size,
        peak_allocated_bytes=peaks,
        tokens_per_second={},
    )
    for name in ("full", "split"):
        info = json.loads((args.output / name / "report.json").read_bytes())
        peaks["full" if name == "full" else "after_restart"] = info["peak_allocated_bytes"]
        report["tokens_per_second"][name] = info["tokens_per_second"]
        report[name] = {k: info[k] for k in ("initial_nll", "final_nll", "parameters", "tokens", "device")}
    atomic_json(args.output / "audit.json", report)
    if report["changed"] or report["full"] != report["split"] or report["completed"] != updates:
        raise RuntimeError("The resumed model differs. Check audit.json")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--profile", choices=DENSE_PROFILES, default="sora")
    p.add_argument("--small", action="store_true", help="Use two updates with one row per backward pass")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
