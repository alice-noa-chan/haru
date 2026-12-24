"""Collect independent examples for deciding when a frozen edit is useful."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from haru.candidate_public import load_heads
from haru.candidate_trial import Examples, collect
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for name in ("base", "data", "source", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    return p


def indices(identity, train_size, valid_size, source):
    unused = unused_rows(identity, train_size, 7168)
    valid = np.random.default_rng(671).permutation(valid_size)
    if len(valid) < 7168:
        raise ValueError("Need 7168 validation rows")
    if source["train"] != checksum(unused[6400:6656]) or source["validation"] != checksum(valid[6400:6528]):
        raise ValueError("Unexpected candidate training or validation rows")
    return {"fit": unused[6656:7168], "first": valid[6912:7040], "repeat": valid[7040:7168]}


def inputs(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    head = load_heads(args.source, binding)["combined"].requires_grad_(False)
    info = dict(binding=binding, seed=identity["seed"], source=digest(args.source / "english.json"))
    return base.eval(), head, identity, info


def load_examples(root, name, record):
    path = root / f"{name}.pt"
    if digest(path) != record["sha256"]:
        raise ValueError("Value examples changed after collection")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["rows"] != record["rows"]:
        raise ValueError("Wrong row selection")
    return Examples(**state["examples"])


def run(args):
    base, _, identity, info = inputs(args)
    meta = load_sample(load_profile("sora"), args.data, identity)
    train, valid = (read_rows(args.data, meta, key) for key in ("train", "valid"))
    source = json.loads((args.source / "english.json").read_bytes())
    splits = indices(identity, len(train), len(valid), source)
    if meta["length"] < 128:
        raise ValueError("Need 128 targets per window")
    args.output.mkdir(parents=True, exist_ok=False)
    records = {}
    for name, rows in splits.items():
        table = train if name == "fit" else valid
        examples = collect(base, torch.tensor(table[rows, :129], dtype=torch.long))
        path = args.output / f"{name}.pt"
        save_atomic(path, dict(rows=checksum(rows), examples=examples._asdict()))
        records[name] = dict(rows=checksum(rows), targets=len(examples.target), sha256=digest(path))
        print(info["seed"], name, len(examples.target), flush=True)
        del examples
    atomic_json(args.output / "examples.json", dict(info=info, splits=records))


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
