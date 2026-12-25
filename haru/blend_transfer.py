"""Compare equal-size training sources and match the training context length."""

import argparse
import json
from pathlib import Path

import torch

from haru.blend_check import compare, decide
from haru.blend_fit import fit, load_blend, load_split
from haru.reasoning_io import digest
from haru.runtime import atomic_json


def split_sources(data):
    # route_data.setup concatenates 128 pilot, 115 education and 13 June rows.
    if data["gold"].shape != (256, 128) or any(v.shape[:2] != (256, 128) for v in data.values()):
        raise ValueError("Need the original training layout")
    return {"pilot": {k: v[:128] for k, v in data.items()}, "extra": {k: v[128:] for k, v in data.items()}}


def assess(model, data):
    if data["gold"].size(1) != 256:
        raise ValueError("Expected 256 validation targets per window")
    index = decide(model, data)["protected"]
    metrics = {"all": compare(data, index)}
    for name, positions in (("first", slice(128)), ("last", slice(128, None))):
        part = {k: v[:, positions] for k, v in data.items()}
        metrics[name] = compare(part, index[:, positions])
    return metrics


@torch.no_grad()
def run(folder):
    path = folder / "transfer.json"
    if path.exists():
        raise FileExistsError(path)
    report = json.loads((folder / "evaluation.json").read_bytes())
    record = report["data"]
    seed = record["info"]["seed"]
    original = Path(__file__).resolve().parents[1] / "results" / "route" / f"examples-{seed}.json"
    if json.loads(original.read_bytes())["info"] != record["info"]:
        raise ValueError("Training order changed")
    train = load_split(folder, record, "train")
    models = {name: fit(part) for name, part in split_sources(train).items()}
    models["combined"] = load_blend(folder, record)
    if digest(folder / "blend.pt") != report["blend"]["sha256"]:
        raise ValueError("Expected the original combined fit")
    results = {}
    for name in ("pilot", "education", "june", "may"):
        data = load_split(folder, record, name)
        results[name] = {key: assess(model, data) for key, model in models.items()}
        actual = results[name]["combined"]["all"]
        expected = report["results"][name]["methods"]["protected"]
        if any(actual[k] != expected[k] for k in ("counts", "fixes", "lost")):
            raise ValueError("Combined control changed")
    atomic_json(path, dict(seed=seed, train=record["files"]["train"]["sha256"], results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
