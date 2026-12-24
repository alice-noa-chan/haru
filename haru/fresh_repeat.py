"""Repeat the half versus original comparison with different training windows."""

import json

import numpy as np
import torch

from haru.fresh_eval import load_mix, sample_tables, summarize
from haru.fresh_trial import materialize, parser, plan, prepare, train
from haru.fresh_variants import measure
from haru.mix_trial import checksum
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows


def repeat_plan(seed, pilot, sizes, first):
    # Sample from the remaining source indices to avoid retrying until the draw looks good.
    available = []
    for source, size in enumerate(sizes, 1):
        old = first["fresh"].reshape(-1, 2)
        used = old[old[:, 0] == source, 1]
        available.append(np.setdiff1d(np.arange(size), used))
    plans = plan(seed + 50000, pilot, len(available[0]), len(available[1]))
    for name in ("half", "fresh"):
        data = plans[name]
        for source, indices in enumerate(available, 1):
            mask = data[:, :, 0] == source
            data[:, :, 1][mask] = indices[data[:, :, 1][mask]]
    if np.intersect1d(first["dense"][:, :, 1], pilot).size:
        raise ValueError("The second draw reused original pilot-source rows")
    return plans


def verify_rows(tables, first, second):
    pool = np.concatenate([materialize(tables, draw[k]) for draw in (first, second) for k in ("dense", "fresh")])
    if len(np.unique(pool, axis=0)) != len(pool):
        raise ValueError("A training window appeared twice across the two draws")


def run(args):
    base, meta, _, extra, tables, first, context = prepare(args)
    path = args.output / "evaluation.json"
    original = json.loads(path.read_bytes())
    if context != original["context"]:
        raise ValueError("Check the first draw")
    identity = torch.load(args.base, map_location="cpu", weights_only=True)["identity"]
    pilot = unused_rows(identity, len(tables[0]), 7776)[7680:].reshape(48, 2)
    plans = repeat_plan(identity["seed"], pilot, [len(t) for t in tables[1:]], first)
    verify_rows(tables, first, plans)
    output = args.output / "repeat"
    if output.exists():
        raise FileExistsError(output)
    context = dict(**context, first=digest(path), draw=2)
    training, models = {}, {}
    for arm in ("dense", "half"):
        train(base, context, tables, plans[arm], output / arm, arm)
        expected = dict(**context, arm=arm, schedule=checksum(plans[arm]))
        models[arm], training[arm] = load_mix(output / arm, base, expected)
    validation = {}
    for name, (table, indices) in sample_tables(args, meta, extra).items():
        if checksum(indices) != original["validation"][name]["rows"]:
            raise ValueError("Changed validation sample")
        metrics = measure(models, table[indices])
        validation[name] = dict(rows=checksum(indices), targets=len(indices) * meta["length"], metrics=metrics)
        print(name, metrics["half"]["delta"], flush=True)
    summary = summarize(validation, "half")
    atomic_json(output / "evaluation.json", dict(training=training, validation=validation, summary=summary))


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
