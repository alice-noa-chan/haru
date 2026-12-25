"""Check how training size and token assignment affect the two-pass decision."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from haru.blend_eval import metrics
from haru.blend_fit import fit, load_blend, load_split
from haru.reasoning_io import digest
from haru.runtime import atomic_json

POLICIES = ("protected", "free", "locked")
SIZES = (48, 96, 192)


def partitions(count):
    if count != 256:
        raise ValueError("Use the original 256 training windows")
    rows = torch.arange(count)
    for fold in range(4):
        held = rows[fold::4]
        rest = rows[rows % 4 != fold]
        order = torch.randperm(len(rest), generator=torch.Generator().manual_seed(920 + fold))
        yield rest[order], held


def subset(data, indices):
    return {k: v[indices] for k, v in data.items()}


def decide(model, data):
    return {p: model.select(data["stats"], data["edits"], data["curvature"], data["top"], policy=p) for p in POLICIES}


def cross_fit(train, size):
    predictions = {p: torch.empty_like(train["gold"]) for p in POLICIES}
    for rest, held in partitions(len(train["gold"])):
        model = fit(subset(train, rest[:size]))
        for name, index in decide(model, subset(train, held)).items():
            predictions[name][held] = index
    return predictions


def compare(data, index):
    """Average over every permutation of the chosen strengths within each window."""
    result = metrics(data, index)
    loss = data["loss"].double()
    correct = (data["top"] == data["gold"].unsqueeze(-1)).double()
    proportions = F.one_hot(index, loss.size(-1)).double().mean(1)

    def gap(values):
        shuffled = (values.mean(1) * proportions).sum(-1)
        actual = values.gather(-1, index.unsqueeze(-1)).squeeze(-1).mean(1)
        return actual - shuffled

    diff = gap(loss)
    net = correct.gather(-1, index.unsqueeze(-1)).squeeze(-1) - correct[..., 0]
    result.update(
        vs_shuffle=diff.mean().item(),
        shuffle_se=(diff.std() / len(diff) ** 0.5).item(),
        net_vs_shuffle=(gap(correct).sum() * index.size(1)).item(),
        net_se=(net.sum(1).std() * len(net) ** 0.5).item(),
    )
    return result


@torch.no_grad()
def run(folder):
    path = folder / "check.json"
    if path.exists():
        raise FileExistsError(path)
    report = json.loads((folder / "evaluation.json").read_bytes())
    record = report["data"]
    model = load_blend(folder, record)
    if digest(folder / "blend.pt") != report["blend"]["sha256"]:
        raise ValueError("Use the evaluated model")
    train = load_split(folder, record, "train")
    folds = {}
    for size in SIZES:
        folds[str(size)] = {p: compare(train, idx) for p, idx in cross_fit(train, size).items()}
    parts = [load_split(folder, record, name) for name in ("pilot", "education", "june")]
    dev = {k: torch.cat([d[k] for d in parts]) for k in train}
    results = {}
    for name, data in dict(train=train, development=dev, may=load_split(folder, record, "may")).items():
        results[name] = {p: compare(data, idx) for p, idx in decide(model, data).items()}
        for policy, actual in results[name].items():
            original = report["results"][name]["methods"][policy]
            if any(actual[k] != original[k] for k in ("counts", "fixes", "lost")):
                raise ValueError("Could not reproduce the original decisions")
    atomic_json(
        path, dict(seed=record["info"]["seed"], model=report["blend"]["sha256"], cross_fit=folds, full_fit=results)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
