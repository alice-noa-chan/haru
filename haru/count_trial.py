"""Compare auxiliary count objectives while keeping ordinary training data fixed."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from haru.architecture.vocabulary import states
from haru.domain_trial import validate
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.schedule_trial import checksum, fit, measure, precision
from haru.v4_pilot import backend_for, read_rows, save_atomic

OBJECTIVES = ("old", "opposite", "absolute", "middle")
FOLLOWUP = {"absolute": ("fit", 0.025), "heavier": ("fit", 0.1), "varied": ("varied", 0.025), "both": ("varied", 0.1)}


def batch(data, device):
    seq, n, delta = zip(*data["records"], strict=True)
    x = torch.nn.utils.rnn.pad_sequence([torch.tensor(ids) for ids in seq], batch_first=True).to(device)
    pos = torch.tensor([len(ids) - 1 for ids in seq], device=device)
    n = torch.tensor(n, device=device) - 1
    d = torch.tensor(delta, device=device)
    choices = torch.tensor(data["choices"], device=device)
    if (
        len(set(data["choices"])) != 9
        or len(choices) != 9
        or int(pos.min()) < 0
        or int((n - d.abs()).min()) < 0
        or int((n + d.abs()).max()) >= 9
    ):
        raise ValueError("Invalid count prompt or answer range")
    return x, pos, choices, n, d


def objective(logits, choices, n, d, mode):
    correct = choices[n + d]
    if mode == "absolute":
        return F.cross_entropy(logits, correct)
    if mode not in ("old", "opposite", "middle"):
        raise ValueError("Unknown answer objective")
    foil = choices[n if mode == "old" else n - d]
    selected = logits.gather(1, torch.stack((correct, foil), dim=1)).float()
    return F.softplus(selected[:, 1] - selected[:, 0]).mean()


def practice(data, device, mode, weight=0.025):
    x, pos, choices, n, d = batch(data, device)
    if len(n) != 1792 or not torch.equal(n[::2], n[1::2]) or not torch.equal(d[::2], -d[1::2]):
        raise ValueError("Use the paired training split")
    order = np.random.default_rng(894).permutation(len(n) // 2).reshape(128, 7)
    ids = torch.tensor((order[:, :, None] * 2 + np.arange(2)).reshape(128, 14), device=device)
    rows = torch.arange(14, device=device)

    def penalty(model, step):
        idx = ids[step]
        where = (rows, pos[idx])
        if mode == "middle":
            final, mid = states(model, x[idx])
            logits = [F.linear(h[where], model.embedding.weight) for h in (final, mid)]
        else:
            logits = [model(x[idx], positions=where)]
        return weight * sum(objective(v, choices, n[idx], d[idx], mode) for v in logits) / len(logits)

    return penalty


@torch.inference_mode()
def score(model, data):
    x, pos, choices, n, d = batch(data, model.embedding.weight.device)
    rows = torch.arange(len(n), device=x.device)
    logits = model(x, positions=(rows, pos)).float()
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid count logits")
    selected = logits[:, choices]
    correct = selected[rows, n + d]
    checks = dict(
        old=correct > selected[rows, n],
        opposite=correct > selected[rows, n - d],
        nine=selected.argmax(1) == n + d,
        open=logits.argmax(1) == choices[n + d],
    )
    return dict(
        items=len(n),
        **{key: dict(correct=int(v.sum()), strict=int((v[::2] & v[1::2]).sum())) for key, v in checks.items()},
    )


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    data = json.loads(args.counts.read_bytes())
    plan = json.loads(args.plan.read_bytes())
    if plan["binding"] != binding or data["tokenizer"] != binding["tokenizer_sha256"]:
        raise ValueError("Wrong plan or tokenizer")
    train, valid = (read_rows(args.data, meta, k) for k in ("train", "valid"))
    validate(plan, identity, len(train), len(valid))
    order = np.asarray(plan["orders"]["uniform"]).reshape(128, 16)
    device = torch.device(args.device)
    train = torch.as_tensor(train[order], dtype=torch.long, device=device)
    val = torch.as_tensor(valid[plan["validation"]["random"]], dtype=torch.long, device=device)
    cfg = dict(
        seed=identity["seed"],
        binding=binding,
        counts=digest(args.counts),
        order=checksum(order),
        lr=0.00005,
        muon=0.0,
        warmup=8,
        batch=16,
        steps=128,
        weight=0.025,
        backend=backend_for(device, "auto"),
        precision=str(precision(device)),
    )
    kernel = {
        "math": SDPBackend.MATH,
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
    }[cfg["backend"]]
    args.output.mkdir(parents=True, exist_ok=False)
    training = {"fit": data["splits"].pop("fit")}
    expanded = "varied" in data["splits"]
    if expanded:
        training["varied"] = data["splits"].pop("varied")
        cfg["weights"] = {k: v[1] for k, v in FOLLOWUP.items()}
        del cfg["weight"]
    labels = tuple(FOLLOWUP) if expanded else ("pilot", "uniform", *OBJECTIVES)
    for label in labels:
        model = copy.deepcopy(base).to(device)
        result = dict(settings=cfg, arm=label)
        print(label, flush=True)
        with sdpa_kernel(kernel):
            if label != "pilot":
                model.requires_grad_(True)
                extra = None
                if expanded:
                    key, weight = FOLLOWUP[label]
                    extra = practice(training[key], device, "absolute", weight)
                elif label != "uniform":
                    extra = practice(training["fit"], device, label)
                result.update(fit(model, "dense", train, val, cfg, auxiliary=extra))
            with torch.autocast(device.type, dtype=precision(device), enabled=device.type == "cuda"):
                result["english"] = measure(model, val, 16)
        model.eval()
        result["tests"] = {k: score(model, v) for k, v in data["splits"].items()}
        if label in OBJECTIVES or expanded:
            path = args.output / (label + ".pt")
            save_atomic(path, dict(settings=cfg, arm=label, model=model.state_dict()))
            result["sha256"] = digest(path)
        print(label, {k: v["opposite"]["strict"] for k, v in result["tests"].items()}, flush=True)
        atomic_json(args.output / (label + ".json"), result)
        del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "counts", "plan", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run(p.parse_args())
