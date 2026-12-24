"""Test regularization on the exact half mix and compare validation token choices."""

import json
import math

from haru.fresh_eval import load_mix, sample_tables, summarize
from haru.fresh_trial import VARIANTS, materialize, parser, prepare
from haru.generalization import compare, score
from haru.joint_eval import load_arm, paired, token_scores
from haru.mix_trial import checksum
from haru.reasoning_io import digest
from haru.runtime import atomic_json


def verify_prefix(name, losses, control):
    start = VARIANTS[name].get("decay_after", 1)
    if name != "dropout" and losses[:start] != control[:start]:
        raise ValueError("The shared training prefix changed")


def measure(models, windows):
    losses, top, targets = token_scores(models, windows, batch_size=4)
    metrics = {}
    for key in models:
        reference = "half" if key in VARIANTS else "dense"
        item = paired(losses, top, targets, key, reference)
        item["delta"] = item.pop("delta_nll")
        metrics[key] = dict(reference=reference, **item)
    return metrics


def run(args):
    path = args.output / "variants.json"
    if path.exists():
        raise FileExistsError(path)
    base, meta, record, extra, tables, schedules, context = prepare(args)
    prior = args.output / "evaluation.json"
    study = json.loads(prior.read_bytes())
    if study["context"] != context:
        raise ValueError("Use the same data and checkpoints as the mix evaluation")
    models = dict(dense=load_arm(args.control / "dense.pt", record, "dense", base))
    training = {}
    for name in ("half", "fresh", *VARIANTS):
        schedule = schedules["half" if name in VARIANTS else name]
        info = dict(**context, arm=name, schedule=checksum(schedule))
        if name in VARIANTS:
            info["options"] = VARIANTS[name]
        model, run_info = load_mix(args.output / name, base, info)
        if name in VARIANTS:
            verify_prefix(name, run_info["losses"], study["training"]["half"]["losses"])
            training[name] = run_info
        elif study["training"][name] != run_info:
            raise ValueError("The original mix trial changed")
        models[name] = model
    results = {}
    for name, (table, indices) in sample_tables(args, meta, extra).items():
        previous = study["validation"][name]
        if checksum(indices) != previous["rows"]:
            raise ValueError("Validation indices changed")
        metrics = measure(models, table[indices])
        for arm in ("dense", "half", "fresh"):
            if not math.isclose(metrics[arm]["nll"], previous["metrics"][arm]["nll"], abs_tol=1e-7, rel_tol=0):
                raise ValueError("Could not reproduce mix validation loss")
        results[name] = dict(rows=checksum(indices), targets=len(indices) * meta["length"], metrics=metrics)
        print(name, {k: round(x["delta"], 6) for k, x in metrics.items()}, flush=True)
    rows = materialize(tables, schedules["half"])
    baseline = score(models["half"], rows)
    fit = {k: compare(score(models[k], rows), baseline) for k in VARIANTS}
    summary = {k: summarize(results, k) for k in VARIANTS}
    atomic_json(
        path, dict(mix_sha256=digest(prior), training=training, validation=results, fit_vs_half=fit, summary=summary)
    )


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
