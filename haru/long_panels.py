"""Select new development panels before reading any model predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from haru.aux_transfer import validation_rows
from haru.fresh_eval import panels
from haru.fresh_trial import sources
from haru.generalization import host_rows, sample_rows
from haru.mix_trial import checksum
from haru.profiles import SORA_PILOT
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, verify_sample
from haru.window_overlap import overlap


def candidates(size, education, june):
    short = panels(size, education, june)
    _, early = validation_rows(size, june)
    pilot = np.random.default_rng(671).permutation(size)[8000:]
    pools = dict(
        pilot=np.setdiff1d(pilot[pilot >= 1024], sample_rows(np.arange(1024, size))),
        education=np.setdiff1d(education["first_valid_rows"], host_rows(education)),
        june=np.setdiff1d(june["first_valid_rows"], np.concatenate((early, host_rows(june, early)))),
    )
    rng = np.random.default_rng(3217)
    return {k: rng.permutation(np.setdiff1d(v, short[k]))[:64] for k, v in pools.items()}


def remove_matches(tables, windows, width=13):
    # Each key refers to one complete window. Remove it if any span matches.
    remaining = {(name, i): rows[i : i + 1] for name, rows in windows.items() for i in range(len(rows))}
    for training in tables:
        matches = overlap(training, {"all": np.ones(len(training), dtype=bool)}, remaining, width)["all"]
        remaining = {k: row for k, row in remaining.items() if not matches[k]["windows"]}
    return {name: np.array([i for key, i in remaining if key == name], dtype=np.int64) for name in windows}


def datasets(args):
    meta = json.loads((args.data / "manifest.json").read_bytes())
    if verify_sample(args.data, meta) != SORA_PILOT:
        raise ValueError("Use the original Sora pilot")
    extra, hashes = sources(args)
    roots = dict(pilot=(args.data, meta), **extra)
    tables = [read_rows(root, m, "train") for root, m in roots.values()]
    return roots, tables, hashes


def make(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    roots, tables, hashes = datasets(args)
    ids = candidates(roots["pilot"][1]["valid"]["windows"], roots["education"][1], roots["june"][1])
    windows = {k: read_rows(root, meta, "valid")[ids[k]] for k, (root, meta) in roots.items()}
    kept = remove_matches(tables, windows)
    count = min(32, *(len(ix) for ix in kept.values()))
    if count < 2:
        raise ValueError("Need multiple clean windows for each source")
    result = {}
    for k, ix in kept.items():
        chosen = ids[k][ix[:count]]
        result[k] = dict(
            candidates=len(ids[k]), removed=len(ids[k]) - len(ix), rows=chosen.tolist(), sha256=checksum(chosen)
        )
    atomic_json(args.output, dict(width=13, sources=hashes, panels=result))
    print({k: (v["candidates"], v["removed"], len(v["rows"])) for k, v in result.items()})


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for key in ("data", "education", "recent", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    return p


if __name__ == "__main__":
    make(parser(__doc__).parse_args())
