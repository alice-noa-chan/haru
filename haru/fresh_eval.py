"""Measure data transfer separately from the fit to individual training windows."""

import copy
import json
import math

import numpy as np
import torch

from haru.aux_transfer import validation_rows
from haru.fresh_trial import ARMS, materialize, parser, prepare
from haru.generalization import compare, host_rows, sample_rows, score
from haru.joint_eval import load_arm
from haru.mix_trial import checksum
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


def panels(size, education, june):
    # Skip the pilot monitor, earlier shuffled screens and the checkpoint comparison.
    original = np.random.default_rng(671).permutation(size)[8000:]
    used = sample_rows(np.arange(1024, size))
    pilot = sample_rows(original[original >= 1024], 64, used)
    _, prior = validation_rows(size, june)
    excluded = np.concatenate((prior, host_rows(june, prior)))
    return dict(
        pilot=pilot,
        education=sample_rows(education["first_valid_rows"], 64, host_rows(education)),
        june=sample_rows(june["first_valid_rows"], 64, excluded),
    )


def load_mix(folder, base, expected):
    path = folder / "model.pt"
    record = json.loads((folder / "train.json").read_bytes())
    if (
        record["info"] != expected
        or record["sha256"] != digest(path)
        or len(record["losses"]) != expected["settings"]["steps"]
        or not all(map(math.isfinite, record["losses"]))
    ):
        raise ValueError("The training run or its schedule changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["info"] != expected:
        raise ValueError("Wrong training checkpoint")
    model = copy.deepcopy(base)
    model.load_state_dict(state["model"])
    return model.eval(), record


def validation(models, samples, reference):
    results = {}
    for name, (table, indices) in samples.items():
        windows = table[indices]
        losses = {k: score(model, windows) for k, model in models.items()}
        metrics = {k: compare(v, losses[reference]) for k, v in losses.items()}
        print(name, {k: round(v["delta"], 6) for k, v in metrics.items()}, flush=True)
        results[name] = dict(rows=checksum(indices), windows=len(indices), metrics=metrics)
    return results


def summarize(results, name):
    changes = [results[key]["metrics"][name]["delta"] for key in ("pilot", "education", "june")]
    avg = sum(changes) / len(changes)
    return dict(mean=avg, worst=max(changes), passes=avg <= -0.001 and max(changes) <= 0.002)


def sample_tables(args, meta, extra):
    indices = panels(meta["valid"]["windows"], extra["education"][1], extra["june"][1])
    roots = dict(pilot=(args.data, meta), **extra)
    return {k: (read_rows(root, m, "valid"), indices[k]) for k, (root, m) in roots.items()}


def fit_changes(models, tables, schedules):
    # The two endpoints form a complete pool. Half uses one column from each.
    endpoints = ("dense", "fresh")
    pool = np.concatenate([materialize(tables, schedules[k]) for k in endpoints])
    if len(np.unique(pool, axis=0)) != len(pool):
        raise ValueError("Training sources share a window")
    before = score(models["base"], pool)
    result = {}
    for name in ("dense", *ARMS):
        mask = np.concatenate([(schedules[name] == schedules[k]).all(axis=2).flatten() for k in endpoints])
        if mask.sum() != len(pool) // 2:
            raise ValueError("Unexpected replacement pattern")
        after = score(models[name], pool)
        result[name] = dict(fitted=compare(after[mask], before[mask]), excluded=compare(after[~mask], before[~mask]))
        print(
            name,
            "fit",
            round(result[name]["fitted"]["delta"], 6),
            "excluded",
            round(result[name]["excluded"]["delta"], 6),
            flush=True,
        )
    return result


def run(args):
    path = args.output / "evaluation.json"
    if path.exists():
        raise FileExistsError(path)
    base, meta, record, extra, tables, schedules, context = prepare(args)
    models = dict(base=base.eval(), dense=load_arm(args.control / "dense.pt", record, "dense", base))
    training = {}
    for arm in ARMS:
        expected = dict(**context, arm=arm, schedule=checksum(schedules[arm]))
        models[arm], training[arm] = load_mix(args.output / arm, base, expected)
    samples = sample_tables(args, meta, extra)
    results = validation(models, samples, "dense")
    summary = {arm: summarize(results, arm) for arm in ARMS}
    fit = fit_changes(models, tables, schedules)
    atomic_json(path, dict(context=context, training=training, validation=results, summary=summary, fit=fit))


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
