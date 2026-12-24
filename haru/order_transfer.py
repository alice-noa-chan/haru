"""Retest guarded and unguarded associations on a disjoint public-task sample."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.architecture.association import AssociationHead, evidence
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json
from haru.transfer_probe import evaluate, examples


class Reader:
    def __init__(self, weights, guarded):
        self.head = AssociationHead(right=6)
        self.head.load_state_dict(weights["head"])
        self.head.threshold = weights["threshold"] if guarded else 0.0
        self.table = weights["table"]

    def __call__(self, hidden, ids, last, draft, *, effort):
        # This single read uses the visible tokens and the dense draft.
        return self.head(*evidence(self.table, ids, last, right=6), ids, draft)


def run(args):
    if args.output.exists():
        raise ValueError("Choose a fresh report path")
    base, identity, binding = load_base(load_profile("sora"), args.base, args.tokenizer)
    weights = torch.load(args.reader, map_location="cpu", weights_only=True)
    if weights["binding"] != binding:
        raise ValueError("Reader and base differ")
    readers = {"mixed": Reader(weights, False), "guarded": Reader(weights, True)}
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    report = dict(
        binding=binding,
        seed=identity["seed"],
        reader_sha256=digest(args.reader),
        threshold=weights["threshold"],
        count=128,
        excluded_seed=182,
        selection_seed=398,
        tasks={},
    )
    for task in ("ARC-Easy", "piqa"):
        path = args.exclude / (task + "-validation.parquet")
        samples = list(examples(path, 128, followup=True))
        result = evaluate(base.eval(), {"dense": base.blocks[-2:]}, readers, tokenizer, samples)
        report["tasks"][task] = dict(sha256=digest(path), scores=result)
        print(task, result, flush=True)
    atomic_json(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "exclude", "reader", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
