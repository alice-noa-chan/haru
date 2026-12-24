"""Fit equally sized reviewers for two final candidate list widths."""

import json

import torch

from haru.architecture.candidates import correction, grouped_correction
from haru.candidate_trial import fit
from haru.context_measure import summarize
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import save_atomic
from haru.value_data import load_examples
from haru.value_trial import realized
from haru.width_data import indices, narrow, narrow_fields, parser

SOURCES = ("draft", "layers", "split", "combined")
WIDTHS = (16, 32)


def edits(heads, values, fields):
    """Give every head the same underlying draft, without access to the label."""
    for count in WIDTHS:
        scores = values[:, :count]
        features = narrow_fields(fields, count)
        for source in SOURCES:
            name = f"{source}_{count}"
            delta, _ = heads[name](features)
            yield name, correction(scores, delta)
            if source == "combined":
                yield f"grouped_{count}", grouped_correction(scores, delta, features)
                if count == 32:
                    # Keep the wider head's features and weights. Only the first 16 can move.
                    yield "restricted_32", correction(scores[:, :16], delta[:, :16])


def fit_heads(train):
    heads = {}
    for count in WIDTHS:
        subset = narrow(train, count)
        for source in SOURCES:
            name = f"{source}_{count}"
            heads[name] = fit(subset, source)
            print("Fitted", name, flush=True)
    return heads


def paired(loss, other):
    change = (loss - other).mean(1)
    return dict(
        delta=change.mean().item(),
        paired_se=(change.std() / len(change) ** 0.5).item(),
        improved_windows=int((change < 0).sum()),
    )


@torch.inference_mode()
def evaluate(heads, data, width=128):
    gold = data.target.view(-1, width)
    baseline = data.old_loss.view_as(gold).double()
    tail = gold >= 16
    original = torch.zeros_like(gold)
    results, losses = {}, {}
    for name, change in edits(heads, data.values, data.fields):
        count = change.size(1)
        target = data.target.masked_fill(data.target >= count, -1)
        loss = baseline - realized(change, target).view_as(gold).double()
        prediction = (data.values[:, :count] + change).argmax(1).view_as(gold)
        row = summarize(loss, prediction, baseline, original, gold, data.seen.view_as(gold))
        row["tail"] = dict(
            delta=(loss - baseline)[tail].mean().item() if tail.any() else None,
            chosen=int((prediction >= 16).sum()),
            correct=int((tail & (gold == prediction)).sum()),
            improved=int((tail & (loss < baseline)).sum()),
        )
        results[name] = row
        losses[name] = loss
    comparisons = {
        name: paired(losses["combined_32"], losses[name])
        for name in ("combined_16", "split_32", "layers_32", "draft_32", "restricted_32")
    }
    return dict(
        targets=gold.numel(),
        nll=baseline.mean().item(),
        correct=int((gold == 0).sum()),
        tail=int(tail.sum()),
        outside=int((gold < 0).sum()),
        results=results,
        combined_vs=comparisons,
    )


def run(args):
    path = args.output / "trial.json"
    weights = args.output / "heads.pt"
    if path.exists() or weights.exists():
        raise FileExistsError("Choose a fresh width trial")
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    record = json.loads((args.output / "examples.json").read_bytes())
    if record["binding"] != binding or record["seed"] != identity["seed"]:
        raise ValueError("Examples belong to a different checkpoint")
    splits = record["splits"]
    for name, rows in indices(identity, meta["train"]["windows"], meta["valid"]["windows"]).items():
        if splits[name]["rows"] != checksum(rows) or splits[name]["targets"] != 128 * len(rows):
            raise ValueError("Width trial rows do not match the planned samples")
    heads = fit_heads(load_examples(args.output, "fit", splits["fit"]))
    params = sum(p.numel() for p in base.parameters()) + sum(p.numel() for p in heads["combined_32"].parameters())
    save_atomic(
        weights, dict(binding=binding, training=splits["fit"], heads={k: h.state_dict() for k, h in heads.items()})
    )
    report = dict(**record, weights=digest(weights), parameters=params, evaluation={})
    for name in ("first", "repeat"):
        result = evaluate(heads, load_examples(args.output, name, splits[name]))
        report["evaluation"][name] = result
        print(identity["seed"], name, {k: round(v["delta"], 6) for k, v in result["results"].items()}, flush=True)
    atomic_json(path, report)


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
