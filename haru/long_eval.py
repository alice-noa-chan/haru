"""Score the 48, 96 and 192 update models on the same reserved English windows."""

import copy
import json
from pathlib import Path

import numpy as np

from haru.fresh_eval import summarize
from haru.fresh_long import ARMS, STEPS, load, setup
from haru.fresh_trial import materialize, parser
from haru.generalization import score
from haru.joint_eval import paired, token_scores
from haru.mix_trial import checksum
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows

RESULTS = Path(__file__).resolve().parents[1] / "results/long-mix"


def panel_rows(args, meta, extra, context):
    plan = json.loads((RESULTS / "panels.json").read_bytes())
    if plan["sources"] != context["sources"] or plan["width"] != 13:
        raise ValueError("Use the pinned source files and panel plan")
    samples = {}
    for key, (root, info) in dict(pilot=(args.data, meta), **extra).items():
        panel = plan["panels"][key]
        ids = np.asarray(panel["rows"], dtype=np.int64)
        if (
            checksum(ids) != panel["sha256"]
            or len(np.unique(ids)) != 32
            or len(ids) != 32
            or min(ids) < 0
            or max(ids) >= info["valid"]["windows"]
        ):
            raise ValueError("Unexpected validation indices")
        samples[key] = read_rows(root, info, "valid")[ids]
    return samples


def assess(models, windows, initial):
    losses, top, targets = token_scores(models, windows, batch_size=4)
    before, choices, original = initial
    if not np.array_equal(targets, original):
        raise ValueError("The starting model was scored against different targets")
    losses.update(before)
    top.update(choices)
    metrics = {}
    for key in ("base", *ARMS):
        item = paired(losses, top, targets, key, "dense")
        item["delta"] = item.pop("delta_nll")
        item["from_start"] = item["nll"] - float(losses["base"].mean())
        metrics[key] = item
    changes = (losses["half"] - losses["dense"]).mean(axis=1)
    return dict(targets=targets.size, metrics=metrics, paired_changes=changes.tolist())


def checkpoints(args, base, plans, context, step):
    models = {}
    for arm in ARMS:
        info = dict(**context, arm=arm, schedule=checksum(plans[arm]))
        models[arm] = load(args.output / arm, info, step, copy.deepcopy(base))
    return models


def training_probes(tables, plans):
    # Both arms see the same first window per batch. Keep these probes fixed through training.
    if not np.array_equal(plans["dense"][:, 0], plans["half"][:, 0]):
        raise ValueError("Expected the same first training row in each update")
    shared = plans["dense"][:, 0]
    return dict(first=materialize(tables, shared[:24]), last=materialize(tables, shared[-24:]))


def run(args):
    path = args.output / "evaluation.json"
    if path.exists():
        raise FileExistsError(path)
    base, meta, extra, tables, plans, context = setup(args)
    base.eval()
    samples = panel_rows(args, meta, extra, context)
    probes = training_probes(tables, plans)
    starts = {k: token_scores({"base": base}, rows, batch_size=4) for k, rows in samples.items()}
    baseline = {k: float(score(base, rows).mean()) for k, rows in probes.items()}
    checks = {}
    for step in STEPS:
        models = checkpoints(args, base, plans, context, step)
        results = {k: assess(models, rows, starts[k]) for k, rows in samples.items()}
        fit = {
            k: {arm: float(score(model, rows).mean()) - baseline[k] for arm, model in models.items()}
            for k, rows in probes.items()
        }
        summary = summarize(results, "half")
        checks[str(step)] = dict(validation=results, summary=summary, training_from_start=fit)
        print(context["settings"]["seed"], step, summary, flush=True)
    training = {k: json.loads((args.output / k / "train.json").read_bytes()) for k in ARMS}
    atomic_json(path, dict(panels=digest(RESULTS / "panels.json"), training=training, checks=checks))


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
