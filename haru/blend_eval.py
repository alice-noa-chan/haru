"""Measure token fixes, lost answers and paired loss changes at each edit strength."""

import argparse
import json
from pathlib import Path

import torch

from haru.architecture.peer_blend import STRENGTHS
from haru.blend_data import PANEL
from haru.blend_fit import load_blend, load_split
from haru.long_eval import RESULTS
from haru.reasoning_io import digest
from haru.runtime import atomic_json


def metrics(data, index):
    gold, loss, top = data["gold"], data["loss"].double(), data["top"]
    selected = loss.gather(-1, index.unsqueeze(-1)).squeeze(-1)
    gate = loss.gather(-1, data["gate"].unsqueeze(-1)).squeeze(-1)
    delta = (selected - loss[..., 0]).mean(1)
    winner = top.gather(-1, index.unsqueeze(-1)).squeeze(-1)
    before, after = top[..., 0] == gold, winner == gold
    fixes = int((after & ~before).sum())
    lost = int((before & ~after).sum())
    counts = torch.bincount(index.flatten(), minlength=len(STRENGTHS))
    return dict(
        nll=selected.mean().item(),
        delta=delta.mean().item(),
        paired_se=(delta.std() / len(delta) ** 0.5).item(),
        vs_gate=(selected - gate).mean().item(),
        correct=int(after.sum()),
        changed=int((winner != top[..., 0]).sum()),
        fixes=fixes,
        lost=lost,
        net=fixes - lost,
        counts=counts.tolist(),
        mean_weight=float(counts.double() @ loss.new_tensor(STRENGTHS)) / index.numel(),
    )


@torch.inference_mode()
def evaluate(model, data):
    methods = {"gate": metrics(data, data["gate"])}
    for i, weight in enumerate(STRENGTHS):
        methods[str(weight)] = metrics(data, torch.full_like(data["gold"], i))
    for policy in ("free", "balanced", "protected", "locked"):
        index = model.select(data["stats"], data["edits"], data["curvature"], data["top"], policy=policy)
        methods[policy] = metrics(data, index)
    primary = methods["protected"]
    passed = primary["delta"] < 0 and primary["net"] > 0 and primary["lost"] <= methods["gate"]["lost"]
    return dict(targets=data["gold"].numel(), methods=methods, passes=passed)


def run(folder):
    path = folder / "evaluation.json"
    if path.exists():
        raise FileExistsError(path)
    record = json.loads((folder / "data.json").read_bytes())
    if record["may"] != digest(PANEL) or record["development"] != digest(RESULTS / "panels.json"):
        raise ValueError("Evaluation rows changed")
    model = load_blend(folder, record)
    seed = record["info"]["seed"]
    peer = json.loads((RESULTS.parent / "peer" / f"english-{seed}.json").read_bytes())["fit"]
    if peer["binding"] != record["info"]["binding"]:
        raise ValueError("Unexpected dense pilot")
    parameters = peer["parameters"] + sum(p.numel() for p in model.parameters())
    names = ("pilot", "education", "june")
    samples = {name: load_split(folder, record, name) for name in ("train", *names, "may")}
    samples["development"] = {k: torch.cat([samples[n][k] for n in names]) for k in samples["pilot"]}
    results = {name: evaluate(model, data) for name, data in samples.items()}
    passed = parameters < 20_000_000 and all(results[n]["passes"] for n in ("development", "may"))
    atomic_json(
        path,
        dict(
            data=record,
            blend=json.loads((folder / "blend.json").read_bytes()),
            results=results,
            parameters=parameters,
            passes=passed,
        ),
    )
    print(seed, parameters, "passes", passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
