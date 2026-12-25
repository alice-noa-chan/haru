"""Fit a loss predictor and a separate check for changes to the best token."""

import argparse
import json
from pathlib import Path

import torch

from haru.architecture.peer_blend import STRENGTHS, PeerBlend, distance, switch_features
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import save_atomic

RIDGE = 0.05


def load_split(folder, record, split):
    path = folder / f"{split}.pt"
    entry = record["files"][split]
    if record["strengths"] != list(STRENGTHS) or digest(path) != entry["sha256"]:
        raise ValueError("Peer outcomes changed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    data = payload["data"]
    if payload["info"] != record["info"] or payload["split"] != split or data["gold"].numel() != entry["targets"]:
        raise ValueError("Unexpected split or model")
    return data


def regress(head, x, y, weights):
    # Each token has unit mass, even when several strengths change its winner.
    if len(x) < 2 or not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise ValueError("Need at least two finite training examples")
    x, y = x.double(), y.double()
    mass = weights.double().reshape(-1, 1)
    mass = mass / mass.sum()
    head.mean.copy_((mass * x).sum(0))
    head.scale.copy_((mass * (x - head.mean).square()).sum(0).sqrt().clamp_min(1e-5))
    x = ((x - head.mean) / head.scale).clamp(-5, 5)
    mx, my = (mass * x).sum(0), (mass * y).sum(0)
    centered = x - mx
    left = centered.T * mass.T
    penalty = RIDGE * torch.eye(x.size(1), dtype=x.dtype)
    coef = torch.linalg.solve(left @ centered + penalty, left @ (y - my))
    head.linear.weight.copy_(coef.T)
    head.linear.bias.copy_(my - mx @ coef)


@torch.no_grad()
def fit(data):
    model = PeerBlend()
    stats, losses, top = data["stats"], data["loss"], data["top"]
    target = (losses[..., 0] - losses[..., -1] + stats[..., 9]) / distance(stats)
    regress(model.gain, stats[..., :11].reshape(-1, 11), target.reshape(-1, 1), torch.ones_like(target))
    changed = top != top[..., :1]
    correct = top == data["gold"].unsqueeze(-1)
    outcomes = torch.stack((correct, correct[..., :1].expand_as(correct)), -1)
    mass = changed.float() / changed.sum(-1, keepdim=True).clamp_min(1)
    x = switch_features(stats, data["edits"])
    regress(model.switch, x[changed], outcomes[changed], mass[changed])
    return model.eval().requires_grad_(False)


def run(folder):
    path = folder / "blend.pt"
    if path.exists() or (folder / "blend.json").exists():
        raise FileExistsError(path)
    record = json.loads((folder / "data.json").read_bytes())
    data = load_split(folder, record, "train")
    model = fit(data)
    info = dict(train=record["files"]["train"]["sha256"], ridge=RIDGE, seed=record["info"]["seed"])
    save_atomic(path, dict(info=info, state=model.state_dict()))
    switches = (data["top"] != data["top"][..., :1]).any(-1)
    atomic_json(
        folder / "blend.json",
        dict(
            info=info,
            sha256=digest(path),
            parameters=sum(p.numel() for p in model.parameters()),
            switch_tokens=int(switches.sum()),
        ),
    )


def load_blend(folder, record):
    summary = json.loads((folder / "blend.json").read_bytes())
    path = folder / "blend.pt"
    info = dict(train=record["files"]["train"]["sha256"], ridge=RIDGE, seed=record["info"]["seed"])
    if summary["sha256"] != digest(path) or summary["info"] != info:
        raise ValueError("Mismatched blend checkpoint")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["info"] != info:
        raise ValueError("Unexpected training source")
    model = PeerBlend()
    model.load_state_dict(payload["state"])
    return model.eval().requires_grad_(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
