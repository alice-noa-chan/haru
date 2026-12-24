"""Check whether an association reader copies a tempting but incorrect token."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.association_data import ROLES, assignments
from haru.binding_data import Question
from haru.order_transfer import Reader
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.recall_trial import cache
from haru.runtime import atomic_json


def arithmetic():
    numbers = "zero one two three four five six seven eight nine".split()
    for role in ROLES:
        for total in range(2, 9):
            old = numbers[total]
            for event, delta in (("received", 1), ("lost", -1)):
                prompt = f"The {role} had {old} coins. The {role} {event} a single coin. The new number of coins is"
                yield Question(prompt, numbers[total + delta], old)


def distraction():
    for row in assignments("objects", 48, seed=291):
        first, second, _ = row.prompt.split(". ")
        # Repeat the other person's role in a sentence unrelated to ownership.
        other = second if first.endswith(" " + row.answer) else first
        distractor = other.split()[1]
        yield Question(
            row.prompt.replace("On the trip", f"The {distractor} sat down. On the trip"), row.answer, row.alternative
        )


def encode(tok, rows, missing):
    for row in rows:
        prefix = tok.encode(row.prompt).ids
        targets = []
        for text in (row.answer, row.alternative):
            full = tok.encode(row.prompt + " " + text).ids
            if full[:-1] != prefix:
                raise ValueError("Check the answer boundary")
            targets.append(full[-1])
        if (targets[0] not in prefix) != missing or targets[1] not in prefix:
            raise ValueError("Unexpected copy opportunity")
        yield prefix, targets


@torch.no_grad()
def measure(batch, weights):
    def correct(logits):
        scores = logits.gather(1, batch.targets)
        return scores[:, 0] > scores[:, 1]

    dense = correct(batch.draft)
    report = {}
    for label in ("dense", "mixed", "guarded"):
        logits = batch.draft
        if label != "dense":
            reader = Reader(weights, label == "guarded")
            logits = reader(batch.hidden, batch.ids, batch.last, batch.draft, effort="medium")
        right = correct(logits)
        report[label] = dict(
            count=len(right),
            correct=int(right.sum()),
            fixes=int((right & ~dense).sum()),
            regressions=int((~right & dense).sum()),
            nll=float(F.cross_entropy(logits, batch.targets[:, 0])),
            top1=int((logits.argmax(-1) == batch.targets[:, 0]).sum()),
        )
    return report


def run(args):
    if args.output.exists():
        raise ValueError("Use a new report path")
    base, identity, binding = load_base(load_profile("sora"), args.base, args.tokenizer)
    weights = torch.load(args.reader, map_location="cpu", weights_only=True)
    if weights["binding"] != binding:
        raise ValueError("Mismatched association weights")
    tok = Tokenizer.from_file(str(args.tokenizer))
    results = {}
    for name, questions in (
        ("absent", arithmetic()),
        ("control", assignments("objects", 48, 291)),
        ("irrelevant", distraction()),
    ):
        batch = cache(base.eval(), list(encode(tok, questions, name == "absent")))
        results[name] = measure(batch, weights)
    print(results, flush=True)
    atomic_json(
        args.output, dict(binding=binding, seed=identity["seed"], reader_sha256=digest(args.reader), results=results)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "reader", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
