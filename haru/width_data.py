"""Freeze one set of dense features for matched lists of 16 and 32 candidates."""

import argparse
from pathlib import Path

import numpy as np
import torch

from haru.candidate_trial import collect
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for name in ("base", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    return p


def indices(identity, train_size, valid_size):
    unused = unused_rows(identity, train_size, 7680)
    valid = np.random.default_rng(671).permutation(valid_size)
    if len(valid) < 7552:
        raise ValueError("Need 7552 validation rows")
    return {"fit": unused[7168:7680], "first": valid[7296:7424], "repeat": valid[7424:7552]}


def narrow_fields(fields, count):
    if count not in (16, 32) or count > fields.size(1):
        raise ValueError("Need enough candidate columns for the requested width")
    if count == fields.size(1):
        return fields
    # The original reviewer uses fractional rank within its own list.
    subset = fields[:, :count].clone()
    subset[..., 0] = torch.arange(count, device=fields.device).float() / (count - 1)
    return subset


def narrow(data, count):
    return data._replace(
        values=data.values[:, :count],
        fields=narrow_fields(data.fields, count),
        target=data.target.masked_fill(data.target >= count, -1),
    )


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    train, valid = (read_rows(args.data, meta, key) for key in ("train", "valid"))
    splits = indices(identity, len(train), len(valid))
    if meta["length"] < 128:
        raise ValueError("Need 128 targets per window")
    args.output.mkdir(parents=True, exist_ok=False)
    records = {}
    for name, rows in splits.items():
        table = train if name == "fit" else valid
        examples = collect(base.eval(), torch.tensor(table[rows, :129], dtype=torch.long), count=32)
        path = args.output / f"{name}.pt"
        save_atomic(path, dict(rows=checksum(rows), examples=examples._asdict()))
        records[name] = dict(rows=checksum(rows), targets=len(examples.target), sha256=digest(path))
        print(identity["seed"], name, len(examples.target), flush=True)
        del examples
    atomic_json(args.output / "examples.json", dict(binding=binding, seed=identity["seed"], splits=records))


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
