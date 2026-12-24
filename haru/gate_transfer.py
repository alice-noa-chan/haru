"""Compare frozen intervention decisions on local multiple-choice validation samples."""

import argparse
import re
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.intervention import PRIOR, STRENGTHS, Decision, Proposal
from haru.gate_cache import context_states
from haru.gate_trial import ARMS, choose, scores, selected
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json
from haru.transfer_probe import compare, encode, sample_indices

TASKS = ("ARC-Easy", "piqa", "ARC-Challenge", "data")


def subset(task, size, count, *, confirm=False):
    pool = np.arange(size)
    if task in ("ARC-Easy", "piqa"):
        for followup in (False, True):
            pool = np.setdiff1d(pool, sample_indices(size, 128, followup))
    if confirm:
        initial = np.random.default_rng(1753).choice(pool, 160, replace=False)
        remaining = np.setdiff1d(pool, initial)
        return np.random.default_rng(4141).choice(remaining, count, replace=False)
    return np.random.default_rng(1753).choice(pool, count, replace=False)


def clean(text):
    return re.sub(r"\[.*?\]", "", text.strip().replace(" [title]", ". ")).replace("  ", " ")


def questions(task, path, count, *, confirm=False):
    from pyarrow.parquet import read_table

    data = read_table(path)
    indices = subset(task, len(data), count, confirm=confirm)
    for row in data.take(indices).to_pylist():
        if task == "data":
            prefix = clean(row["activity_label"] + ": " + row["ctx_a"] + " " + row["ctx_b"].capitalize())
            options = list(map(clean, row["endings"]))
            gold = int(row["label"])
        else:
            if task == "piqa":
                prompt = row["goal"]
                options = [row["sol1"], row["sol2"]]
                gold = int(row["label"])
            else:
                prompt = row["question"]
                options = row["choices"]["text"]
                gold = row["choices"]["label"].index(row["answerKey"])
            prefix = f"Question: {prompt}\nAnswer:"
        if not 0 <= gold < len(options):
            raise ValueError("Missing validation label")
        yield prefix, options, gold


def load_decision(path, binding, reader_hash, width):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["binding"] != binding or state["reader_sha256"] != reader_hash:
        raise ValueError("Decision, reader and base must match")
    inputs, target, _ = ARMS[state["arm"]]
    context = state.get("context", False)
    gate = Decision(width * (2 if context else 1), inputs, 4 if target == "strength" else 1)
    gate.load_state_dict(state["gate"])
    return gate.eval(), state["cutoff"], context


def actions(gates, features, context, cutoff):
    zeros = torch.zeros(len(features), dtype=torch.long)
    picks = {"dense": zeros, "always": zeros + 3, "confidence": 3 * (features[:, PRIOR] > cutoff).long()}
    extended = torch.cat((features, context), dim=1)
    for name, (gate, limit, extra) in gates.items():
        picks[name] = choose(scores(gate(extended if extra else features)), limit)
    return picks


def answer_positions(rows):
    tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor(row[0]) for row in rows], batch_first=True)
    offsets = [range(start - 1, len(ids) - 1) for ids, start, *_ in rows]
    r = torch.tensor([i for i, span in enumerate(offsets) for _ in span])
    pos = torch.tensor([t for span in offsets for t in span])
    return tokens, r, pos


@torch.inference_mode()
def batch_scores(base, reader, gates, rows):
    tokens, r, pos = answer_positions(rows)
    inputs = tokens[:, :-1]
    hidden, context = context_states(base, inputs)
    total = {}
    for idx in torch.arange(len(r)).split(64):
        ri, p = r[idx], pos[idx]
        state = hidden[ri, p]
        draft = F.linear(state, base.embedding.weight)
        features, edit = reader(state, inputs[ri], p, draft)
        decisions = actions(gates, features, context[ri, p], reader.cutoff)
        # Choose first. Only the scorer receives the answer token.
        target = tokens[ri, p + 1]
        ll = torch.stack([-F.cross_entropy(torch.lerp(draft, edit, a), target, reduction="none") for a in STRENGTHS], 1)
        for name, choice in decisions.items():
            if name not in total:
                total[name] = [torch.zeros(len(rows)), 0]
            total[name][0].scatter_add_(0, ri, selected(ll, choice))
            total[name][1] += int((choice != 0).sum())
    return total, len(r)


def evaluate(base, reader, gates, tok, samples):
    return evaluate_batches(tok, samples, lambda rows: batch_scores(base, reader, gates, rows))


def evaluate_batches(tok, samples, score, *, references=None):
    rows = encode(tok, samples)
    scores, active = {}, {}
    tokens = 0
    for start in range(0, len(rows), 16):
        part = rows[start : start + 16]
        values, size = score(part)
        tokens += size
        for name, (totals, used) in values.items():
            if name not in scores:
                scores[name] = [np.full(len(options), np.nan) for _, options, _ in samples]
                active[name] = 0
            active[name] += used
            for (_, _, index, option, length), value in zip(part, totals.tolist(), strict=True):
                scores[name][index][option] = value / length
    if not all(np.isfinite(v).all() for values in scores.values() for v in values):
        raise ValueError("Invalid option score")
    predictions = {name: np.array([v.argmax() for v in values]) for name, values in scores.items()}
    gold = np.array([i for _, _, i in samples])
    results = {
        name: dict(**compare(pred, predictions["dense"], gold), accepted=active[name])
        for name, pred in predictions.items()
    }
    report = dict(items=len(samples), answer_tokens=tokens, results=results)
    if references:
        report["paired"] = {
            name: compare(predictions[name], predictions[reference], gold) for name, reference in references.items()
        }
    return report


def load_models(args):
    base, identity, binding = load_base(load_profile("sora"), args.base, args.tokenizer)
    state = torch.load(args.reader, weights_only=True, map_location="cpu")
    if state["binding"] != binding:
        raise ValueError("Wrong reader")
    reader = Proposal(state).eval()
    reader_hash = digest(args.reader)
    files = {}
    for seed in (233, 997):
        for arm in ARMS:
            files[f"{arm}_{seed}"] = args.root / f"decisions-{identity['seed']}-{seed}" / (arm + ".pt")
        for arm in ("last", "context", "matched", "combined"):
            files[f"{arm}_{seed}"] = args.root / f"context-{identity['seed']}" / f"{arm}_{seed}.pt"
    gates = {name: load_decision(path, binding, reader_hash, base.cfg.width) for name, path in files.items()}
    info = dict(
        binding=binding,
        base_seed=identity["seed"],
        reader_sha256=reader_hash,
        decisions={key: digest(path) for key, path in files.items()},
    )
    return base.eval(), reader, gates, info


def run(args):
    if args.output.exists():
        raise ValueError("Choose a fresh report path")
    base, reader, gates, info = load_models(args)
    tok = Tokenizer.from_file(str(args.tokenizer))
    report = dict(**info, selection_seed=1753, tasks={})
    for key in TASKS:
        path = args.exclude / (key + "-validation.parquet")
        samples = list(questions(key, path, 160))
        result = evaluate(base, reader, gates, tok, samples)
        report["tasks"]["hellaswag" if key == "data" else key] = dict(**result, sha256=digest(path))
        print(key, {k: v["correct"] for k, v in result["results"].items()}, flush=True)
    atomic_json(args.output, report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "reader", "tokenizer", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("runs"))
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--exclude", type=Path, required=True)
    run(p.parse_args())
