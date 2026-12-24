"""Measure open-vocabulary answers and abstention at every shared reader depth."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.architecture.links import combine, follow
from haru.architecture.reasoning import EFFORTS
from haru.link_data import HOPS, Chains, batch
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_reader
from haru.runtime import atomic_json


def metrics(pred, gold, draft):
    if len(pred) % 2 or pred.shape != gold.shape or pred.shape != draft.shape:
        raise ValueError("Need complete pairs and one draft per prompt")
    changed = pred != draft
    if (gold < 0).all():
        return dict(overrides=int(changed.sum()))
    correct = pred == gold
    before = draft == gold
    return dict(
        correct=int(correct.sum()),
        strict=int(correct.view(-1, 2).all(-1).sum()),
        overrides=int(changed.sum()),
        fixed=int((correct & ~before).sum()),
        lost=int((~correct & before).sum()),
    )


@torch.inference_mode()
def evaluate(base, readers, examples):
    answers = {"dense": []}
    for name in readers:
        for effort in EFFORTS:
            if effort != "none":
                answers[name + "-" + effort] = []
    for start in range(0, len(examples), 16):
        ids, last, _, _ = batch(examples[start : start + 16])
        dense = base(ids, positions=(torch.arange(len(ids)), last))
        answers["dense"].append(dense.argmax(-1))
        for name, reader in readers.items():
            links, query = reader(ids)
            steps = follow(ids, last, links, query, reader.vocab, max(EFFORTS.values()))
            for i, (_, finished) in enumerate(steps, 1):
                for effort, n in EFFORTS.items():
                    if n == i:
                        answers[name + "-" + effort].append(combine(dense, finished).argmax(-1))
    gold = torch.tensor([x.path[-1] if x.path else -1 for x in examples])
    draft = torch.cat(answers["dense"])
    return {name: metrics(torch.cat(rows), gold, draft) for name, rows in answers.items()}


def run(args):
    if args.output.exists() or args.pairs < 1:
        raise ValueError("Use a new output file and positive pair count")
    base, _, binding = load_base(load_profile("sora"), args.base, args.tokenizer)
    paths = dict(local=args.local, route=args.route)
    if args.varied:
        paths["varied"] = args.varied
    if args.robust:
        paths["robust"] = args.robust
    if args.span:
        paths["span"] = args.span
    if args.longer:
        paths["longer"] = args.longer
    readers = {k: load_reader(base, binding, path).reader for k, path in paths.items()}
    chains = Chains(Tokenizer.from_file(str(args.tokenizer)))
    result = {}
    splits = ("held", "verb", "question", "both", "broken", "fresh", "denied", "transfer")
    if args.span:
        splits += ("road", "no_road")
    if args.longer:
        splits += ("bridge", "no_bridge", "choice")
    for split in splits:
        result[split] = {}
        for n in HOPS:
            examples = chains.cases(n, split, args.pairs)
            result[split][n] = evaluate(base, readers, examples)
        print(
            split,
            [v[next(reversed(paths)) + "-xhigh"].get("strict") for v in result[split].values()],
            flush=True,
        )
    atomic_json(
        args.output,
        dict(binding=binding, pairs=args.pairs, readers={k: digest(p) for k, p in paths.items()}, results=result),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "tokenizer", "local", "route", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--pairs", type=int, default=32)
    p.add_argument("--varied", type=Path)
    p.add_argument("--robust", type=Path)
    p.add_argument("--span", type=Path)
    p.add_argument("--longer", type=Path)
    run(p.parse_args())
