"""Continue identical pilot weights on each controlled topic plan."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.schedule_trial import checksum, fit, measure, precision
from haru.train_reasoning import unused_rows
from haru.v4_pilot import backend_for, read_rows, save_atomic

ARMS = ("uniform", "science", "procedure", "mixed", "late")


def validate(plan, identity, ntrain, nvalid):
    orders = plan["orders"]
    tests = plan["validation"]
    if plan["seed"] != identity["seed"] or set(orders) != set(ARMS) or set(tests) != {"random", "science", "procedure"}:
        raise ValueError("Wrong plan identity or groups")
    pool = unused_rows(identity, ntrain, ntrain - identity["batch"] * identity["updates"])[5720:]
    if orders["uniform"] != pool[:2048].tolist():
        raise ValueError("The control must use the original unseen rows")
    allowed = set(pool.tolist())
    for name, order in orders.items():
        if len(order) != 2048 or len(set(order)) != 2048 or not set(order) <= allowed:
            raise ValueError("Invalid or repeated training row")
        if name != "uniform" and len(set(order) - set(orders["uniform"])) != 384:
            raise ValueError("Wrong topic share")
    if sorted(orders["mixed"]) != sorted(orders["late"]):
        raise ValueError("Curriculum must preserve every mixed row")
    valid = [v for group in tests.values() for v in group]
    if (
        len(tests["random"]) != 128
        or any(len(tests[k]) != 64 for k in ("science", "procedure"))
        or len(set(valid)) != 256
    ):
        raise ValueError("Use disjoint validation groups of the expected sizes")
    shuffle = np.random.default_rng(671).permutation(nvalid)
    if tests["random"] != shuffle[2560:2688].tolist() or not set(valid) <= set(shuffle[2560:].tolist()):
        raise ValueError("Unexpected validation rows")


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    plan = json.loads(args.plan.read_bytes())
    if plan["binding"] != binding:
        raise ValueError("Wrong data plan for this checkpoint")
    meta = load_sample(profile, args.data, identity)
    tr, va = (read_rows(args.data, meta, k) for k in ("train", "valid"))
    validate(plan, identity, len(tr), len(va))
    cfg = dict(
        seed=identity["seed"],
        lr=0.00005,
        muon=0.0,
        warmup=8,
        batch=16,
        steps=128,
        binding=binding,
        plan_sha256=digest(args.plan),
        torch=str(torch.__version__),
    )
    device = torch.device(args.device)
    cfg.update(
        device=torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        precision=str(precision(device)),
        backend=backend_for(device, "auto"),
    )
    kernel = {
        "math": SDPBackend.MATH,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
    }[cfg["backend"]]
    validation = {k: torch.as_tensor(va[ids], dtype=torch.long, device=device) for k, ids in plan["validation"].items()}
    cfg["validation"] = {k: checksum(ids) for k, ids in plan["validation"].items()}
    args.output.mkdir(parents=True, exist_ok=False)
    for label in ("pilot", *ARMS):
        model = profile.build()
        model.load_state_dict(base.state_dict())
        model.to(device)
        result = dict(settings=cfg, arm=label)
        print(label, flush=True)
        with sdpa_kernel(kernel):
            if label != "pilot":
                order = np.asarray(plan["orders"][label]).reshape(128, 16)
                train = torch.as_tensor(tr[order], dtype=torch.long, device=device)
                result.update(order=checksum(order), **fit(model, "dense", train, validation["random"], cfg))
            with torch.autocast(device.type, dtype=precision(device), enabled=device.type == "cuda"):
                result["groups"] = {k: measure(model, x, 16) for k, x in validation.items()}
        if label != "pilot":
            path = args.output / (label + ".pt")
            save_atomic(path, dict(settings=cfg, arm=label, model=model.state_dict()))
            result["sha256"] = digest(path)
        print(label, {k: round(m["nll"], 5) for k, m in result["groups"].items()}, flush=True)
        atomic_json(args.output / (label + ".json"), result)
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "plan", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(p.parse_args())
