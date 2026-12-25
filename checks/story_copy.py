"""Measure the first generated word without presenting either answer to the model."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from checks.story_events import challenge, handoffs, longer_chains, varied_practice
from checks.story_memory import check_splits, examples
from checks.story_practice import stories
from checks.story_quality import cases
from haru.inference import generate_ids
from haru.profiles import STORY_PROFILES, load_profile
from haru.reasoning_io import load_base
from haru.runtime import atomic_json
from haru.story_copy import load_pointer, train_pointer
from haru.v4_pilot import save_atomic


def first_word(task, choice):
    if task == "color":
        return choice.split()[0]
    if task == "holder":
        return choice.removesuffix("입니다.").removesuffix("예요.")
    raise ValueError("Only colors and holders have copy labels")


def practice():
    for task, prompts, choices in examples(False):
        for prompt, choice in zip(prompts, choices, strict=True):
            yield prompt, first_word(task, choice)
    for i, (prompts, _) in enumerate(stories()):
        if i % 3 == 2:
            for prompt in prompts:
                yield prompt, None


def evaluate(model, tokenizer, pointer, rows):
    results = []
    for task, prompts, choices in rows:
        outputs = []
        for prompt in prompts:
            prefix = tokenizer.encode(prompt).ids
            ids = generate_ids(model, tokenizer, prompt, 8, pointer=pointer)
            outputs.append(ids[len(prefix) :])
        expected = [first_word(task, c) for c in choices]
        targets = [tokenizer.encode(" " + word).ids for word in expected]
        good = [row[: len(target)] == target for row, target in zip(outputs, targets, strict=True)]
        results.append(dict(task=task, expected=expected, text=[tokenizer.decode(r) for r in outputs], correct=good))
    summary = {}
    for key in ("all", "holder", "color"):
        subset = [r["correct"] for r in results if key in ("all", r["task"])]
        summary[key] = dict(pairs=len(subset), strict=sum(map(all, subset)), correct=sum(map(sum, subset)))
    return dict(summary=summary, samples=results)


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    model, _, binding = load_base(load_profile(args.profile), args.base, args.tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    train = list(practice())
    if args.varied:
        train.extend(varied_practice())
    if args.handoffs:
        train.extend(handoffs())
    fixed = [(k, ps, cs) for _, _, k, ps, cs in cases() if k != "state"]
    sets = dict(transfer=list(examples(True)), fixed=fixed, challenge=list(challenge()), longer=list(longer_chains()))
    check_splits(tok, dict(train=[("", [p], []) for p, _ in train], **sets))
    torch.manual_seed(args.seed)
    pointer = train_pointer(tok, train, 120, reduced=args.reduced, latest=args.latest, stream=args.stream)
    args.output.mkdir(parents=True)
    path = args.output / "pointer.pt"
    save_atomic(path, dict(binding=binding, symbols=pointer.symbols, pointer=pointer.state_dict(), latest=args.latest))
    loaded = load_pointer(path, binding)
    info = dict(
        binding=binding,
        seed=args.seed,
        stream=args.stream,
        steps=120,
        varied=args.varied,
        handoffs=args.handoffs,
        reduced=args.reduced,
        latest=args.latest,
        examples=len(train),
        parameters=sum(p.numel() for p in loaded.parameters()),
    )
    results = {}
    for name, head in (("dense", None), ("pointer", loaded)):
        results[name] = {}
        for split, rows in sets.items():
            record = evaluate(model.eval(), tok, head, rows)
            results[name][split] = record
            print(name, split, record["summary"], flush=True)
    atomic_json(args.output / "report.json", dict(settings=info, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--profile", choices=STORY_PROFILES, default="haru")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--stream", action="store_true", help="Recompute groups of up to 32 pointer examples")
    parser.add_argument("--varied", action="store_true", help="Add practice with other word orders and distractors")
    parser.add_argument("--handoffs", action="store_true", help="Practice two consecutive handoffs")
    parser.add_argument("--latest", action="store_true", help="Score the last occurrence instead of using a GRU")
    parser.add_argument(
        "--reduced", action="store_true", help="Use only two negation characters with the role features"
    )
    run(parser.parse_args())
