"""Compare frozen experimental variants on identical local ARC and PIQA validation items."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.recall import RecallHead
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json


def sample_indices(size, count, followup=False):
    initial = np.random.default_rng(182).choice(size, count, replace=False)
    if not followup:
        return initial
    remaining = np.setdiff1d(np.arange(size), initial)
    return np.random.default_rng(398).choice(remaining, count, replace=False)


def examples(path, count, *, followup=False):
    from pyarrow.parquet import read_table

    data = read_table(path)
    indices = sample_indices(len(data), count, followup)
    for row in data.take(indices).to_pylist():
        if "choices" in row:
            choices = row["choices"]["text"]
            correct = row["choices"]["label"].index(row["answerKey"])
            question = row["question"]
        else:
            choices = [row["sol1"], row["sol2"]]
            correct = int(row["label"])
            question = row["goal"]
        if not 0 <= correct < len(choices):
            raise ValueError("Missing answer in the validation set")
        yield f"Question: {question}\nAnswer:", choices, correct


def encode(tok, samples):
    rows = []
    for index, (prompt, choices, _) in enumerate(samples):
        prefix = tok.encode(prompt).ids
        for option, text in enumerate(choices):
            tokens = tok.encode(prompt + " " + text).ids
            if tokens[: len(prefix)] != prefix or not text or not len(prefix) < len(tokens) <= 513:
                raise ValueError("Check answer boundary and context")
            rows.append((tokens, len(prefix), index, option, len(text)))
    return sorted(rows, key=lambda row: len(row[0]))


@torch.inference_mode()
def batch_scores(base, tails, readers, rows):
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(row[0]) for row in rows], batch_first=True)
    offsets = [range(start - 1, len(tokens) - 1) for tokens, start, *_ in rows]
    row = torch.tensor([i for i, span in enumerate(offsets) for _ in span])
    col = torch.tensor([t for span in offsets for t in span])
    targets = ids[row, col + 1]
    inputs = ids[:, :-1]
    stem, rope = base.embed(inputs)
    for block in base.blocks[:-2]:
        stem = block(stem, rope)

    def score(logits):
        losses = F.cross_entropy(logits, targets, reduction="none")
        return torch.zeros(len(rows)).scatter_add_(0, row, -losses).tolist()

    output = {}
    for key, blocks in tails.items():
        hidden = base.norm(blocks[1](blocks[0](stem, rope), rope))
        logits = F.linear(hidden[row, col], base.embedding.weight)
        output[key] = score(logits)
        if key != "dense":
            continue
        for name, head in readers.items():
            reviewed = []
            for indices in torch.arange(len(row)).split(64):
                take = row[indices]
                reviewed.append(head(hidden[take], inputs[take], col[indices], logits[indices], effort="medium"))
            output[name] = score(torch.cat(reviewed))
    return output


def compare(pred, reference, gold):
    right = pred == gold
    original = reference == gold
    return dict(
        correct=int(right.sum()),
        changed=int((reference != pred).sum()),
        fixes=int((right & ~original).sum()),
        regressions=int((original & ~right).sum()),
    )


def evaluate(base, tails, readers, tok, samples):
    rows = encode(tok, samples)
    scores = {key: [np.full(len(options), np.nan) for _, options, _ in samples] for key in [*tails, *readers]}
    for start in range(0, len(rows), 12):
        batch = rows[start : start + 12]
        for key, values in batch_scores(base, tails, readers, batch).items():
            for (_, _, index, option, length), value in zip(batch, values, strict=True):
                scores[key][index][option] = value / length
    if not all(np.isfinite(row).all() for lists in scores.values() for row in lists):
        raise ValueError("Every option must have a finite score")
    predictions = {key: np.array([row.argmax() for row in choices]) for key, choices in scores.items()}
    gold = np.array([i for _, _, i in samples])
    report = {key: compare(pred, predictions["dense"], gold) for key, pred in predictions.items()}
    if "enriched" in predictions:
        report["enriched_vs_uniform"] = compare(predictions["enriched"], predictions["uniform"], gold)
    return report


def run(args):
    if args.output.exists() or args.count < 1:
        raise ValueError("Use a fresh output path and positive count")
    base, identity, binding = load_base(load_profile("sora"), args.base, args.tokenizer)
    base.eval()
    tok = Tokenizer.from_file(str(args.tokenizer))
    tails = {"dense": base.blocks[-2:]}
    files = {
        "uniform": args.mix / "uniform.pt",
        "enriched": args.mix / "enriched.pt",
        "protected": args.recall / "protected.pt",
    }
    head = RecallHead(base.cfg.width)
    for key, path in files.items():
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if weights["binding"] != binding:
            raise ValueError("Use the same base for all probes")
        if key == "protected":
            if not weights["linked"]:
                raise ValueError("Use the protected linked head")
            head.load_state_dict(weights["head"])
        else:
            tails[key] = copy.deepcopy(tails["dense"])
            tails[key].load_state_dict(weights["tail"])
    report = dict(
        binding=binding,
        seed=identity["seed"],
        count=args.count,
        selection_seed=182,
        artifacts={name: digest(path) for name, path in files.items()},
        tasks={},
    )
    for task in ("ARC-Easy", "piqa"):
        path = args.exclude / (task + "-validation.parquet")
        result = evaluate(base, tails, {"protected": head}, tok, list(examples(path, args.count)))
        report["tasks"][task] = dict(sha256=digest(path), scores=result)
        print(task, result, flush=True)
    atomic_json(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "exclude", "mix", "recall", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
