"""Learn how much loss each gated peer depth saves over the draft."""

import argparse
import json
from pathlib import Path

import torch

from haru.architecture.peer_route import FEATURES, DepthRouter
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import save_atomic

RIDGE = 0.05


@torch.no_grad()
def fit(features, losses):
    if (
        features.shape[:-1] != losses.shape[:-1]
        or features.size(-1) != FEATURES
        or losses.size(-1) != 5
        or not torch.isfinite(features).all()
        or not torch.isfinite(losses).all()
    ):
        raise ValueError("Need finite draft features and five matched losses")
    x = features.reshape(-1, FEATURES).double()
    y = (losses[..., :1] - losses[..., 1:]).reshape(-1, 4).double()
    if len(x) < 2:
        raise ValueError("Need multiple training tokens")
    router = DepthRouter()
    router.mean.copy_(x.mean(0))
    router.scale.copy_(x.std(0).clamp_min(1e-5))
    x = ((x - router.mean) / router.scale).clamp(-5, 5)
    # Leave the intercept unpenalized after clipping the feature values.
    centered = x - x.mean(0)
    penalty = RIDGE * len(x) * torch.eye(FEATURES, dtype=x.dtype)
    weights = torch.linalg.solve(centered.T @ centered + penalty, centered.T @ (y - y.mean(0)))
    router.gains.weight.copy_(weights.T)
    router.gains.bias.copy_(y.mean(0) - x.mean(0) @ weights)
    return router.eval().requires_grad_(False)


def run(folder):
    path = folder / "router.pt"
    if path.exists() or (folder / "router.json").exists():
        raise FileExistsError(path)
    record = json.loads((folder / "examples.json").read_bytes())
    source = folder / "examples.pt"
    if digest(source) != record["sha256"]:
        raise ValueError("Routing examples changed")
    examples = torch.load(source, map_location="cpu", weights_only=True)
    data = examples["data"]
    if examples["info"] != record["info"] or data["gold"].numel() != record["targets"]:
        raise ValueError("Training report mismatch")
    router = fit(data["x"], data["loss"])
    info = dict(**record["info"], examples=record["sha256"], ridge=RIDGE)
    save_atomic(path, dict(info=info, router=router.state_dict()))
    atomic_json(
        folder / "router.json",
        dict(info=info, sha256=digest(path), parameters=sum(p.numel() for p in router.parameters())),
    )


def load_router(folder, binding, peer):
    path = folder / "router.pt"
    report = json.loads((folder / "router.json").read_bytes())
    info = report["info"]
    if (
        info["binding"] != binding
        or info["ridge"] != RIDGE
        or report["sha256"] != digest(path)
        or any(info["files"][k] != digest(peer / f"{k}.pt") for k in ("repeat", "decision"))
    ):
        raise ValueError("Use the matching router, pilot and peer gate")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["info"] != info:
        raise ValueError("Router checkpoint mismatch")
    router = DepthRouter()
    router.load_state_dict(state["router"])
    return router.eval().requires_grad_(False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
