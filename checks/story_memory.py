"""Fit a sentence reader on practice stories and measure its transfer to new wording."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from checks.story_practice import stories
from checks.story_quality import cases, summarize
from haru.architecture.story_memory import StoryMemory, vocabulary
from haru.fact_loss import fact_losses
from haru.profiles import load_profile
from haru.reasoning_io import load_base
from haru.runtime import atomic_json
from haru.story_reader import dense_scores, load_reader
from haru.v4_pilot import save_atomic

SEEDS = (41, 42, 43)
STEPS = 120


def examples(held_out):
    for i, (prompts, choices) in enumerate(stories(held_out=held_out)):
        task = ("color", "holder", "state")[i % 3]
        if task == "state":
            continue
        yield task, prompts, choices
        if not held_out:
            # Add unrelated events without changing the original answer.
            delay = " 바람이 불었어요. 나무가 살랑살랑 흔들렸어요."
            delayed = []
            for prompt in prompts:
                story, question = prompt.rsplit(". ", 1)
                delayed.append(f"{story}.{delay} {question}")
            yield task, delayed, choices


def questions(rows):
    return [(prompt, choices) for _, prompts, choices in rows for prompt in prompts]


def check_splits(tokenizer, sets):
    seen = set()
    for rows in sets.values():
        current = {tuple(tokenizer.encode(p).ids) for p, _ in questions(rows)}
        if current & seen:
            raise ValueError("Training and evaluation prompts must be separate")
        seen.update(current)


def fit(reader, features, scores):
    optimizer = torch.optim.AdamW(reader.parameters(), lr=0.02)
    for _ in range(STEPS):
        optimizer.zero_grad(set_to_none=True)
        combined = scores + reader(*features)
        _, loss = fact_losses(combined.view(-1, 2, 2))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return reader.eval()


def metrics(rows, scores):
    scores = scores.reshape(-1, 2, 2)
    labels = [task for task, _, _ in rows]
    result = {"all": summarize(scores)}
    for task in sorted(set(labels)):
        result[task] = summarize(scores[[i for i, label in enumerate(labels) if label == task]])
    return result


@torch.no_grad()
def evaluate(reader, rows, scores):
    features, lengths = reader.prepare(questions(rows))
    full = scores + reader(features, lengths)
    features[:, :, 0] = 0
    no_query = scores + reader(features, lengths)
    return dict(full=metrics(rows, full), no_query=metrics(rows, no_query))


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    model, _, binding = load_base(load_profile("haru"), args.base, args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    sets = dict(
        practice=list(examples(False)),
        transfer=list(examples(True)),
        fixed=[(task, prompts, choices) for _, _, task, prompts, choices in cases()],
    )
    check_splits(tokenizer, sets)
    prompts = questions(sets["practice"])
    symbols = vocabulary(p for p, _ in prompts)
    scores = {k: dense_scores(model.eval(), tokenizer, questions(rows)) for k, rows in sets.items()}
    args.output.mkdir(parents=True)
    base = {k: metrics(rows, scores[k]) for k, rows in sets.items()}
    results = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        reader = StoryMemory(symbols)
        fit(reader, reader.prepare(prompts), scores["practice"])
        path = args.output / f"reader-{seed}.pt"
        save_atomic(path, dict(binding=binding, symbols=symbols, reader=reader.state_dict()))
        reader = load_reader(path, binding)
        results[seed] = {k: evaluate(reader, rows, scores[k]) for k, rows in sets.items()}
        print(seed, {k: v["full"]["all"]["strict"] for k, v in results[seed].items()}, flush=True)
    settings = dict(
        binding=binding,
        steps=STEPS,
        parameters=sum(p.numel() for p in reader.parameters()),
        torch=str(torch.__version__),
    )
    atomic_json(args.output / "report.json", dict(settings=settings, base=base, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
