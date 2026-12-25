"""Measure how a change in vocabulary training data affects the same Korean texts."""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from checks.korean_sources import SOURCES
from checks.story_overlap import PromptIndex, evaluation_prompts, normalized
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_data import fit

MIX = dict(story=50, textbooks=20, wiki=15, web=15)


def records(root, source, split, index):
    expected = "program_rules" if source == "rules" else source
    with (root / f"{source}.{split}.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("source") != expected or row.get("split") != split:
                raise ValueError("Unexpected source or split")
            text = row["text"].strip()
            key = normalized(text)
            if key and "<pad>" not in text and "<eos>" not in text and not index.matches(key):
                yield hashlib.sha256(key.encode()).digest(), text


def validation(root, index, limit):
    seen, texts = set(), {}
    for source in SOURCES:
        group = []
        for key, text in records(root, source, "val", index):
            if key not in seen and len(group) < limit:
                group.append(text)
            seen.add(key)
        if not group:
            raise ValueError(f"No eligible validation text in {source}")
        texts[source] = group
    return seen, texts


def training(root, index, reserved, quotas):
    """Stop each source on a complete document and exclude all eligible validation records."""
    seen = set(reserved)
    groups = {}
    for source, quota in quotas.items():
        group, size = [], 0
        for key, text in records(root, source, "train", index):
            if key in seen or len(text) > quota - size:
                continue
            seen.add(key)
            group.append(text)
            size += len(text)
            if size >= quota * 0.995:
                break
        if not group or size < quota * 0.995:
            raise ValueError(f"Not enough unique training text in {source}")
        groups[source] = group
    return groups


def describe(texts):
    return dict(
        documents=len(texts),
        characters=sum(map(len, texts)),
        sha256=hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest(),
    )


def measure(tokenizer, texts):
    lengths = []
    for start in range(0, len(texts), 64):
        batch = texts[start : start + 64]
        for text, result in zip(batch, tokenizer.encode_batch(batch), strict=True):
            if tokenizer.decode(result.ids) != text:
                raise ValueError("The tokenizer changed the input text")
            lengths.append(len(result.ids))
    return dict(
        tokens=sum(lengths),
        tokens_per_character=sum(lengths) / sum(map(len, texts)),
        rows_256=sum((n + 255) // 256 for n in lengths),
    )


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.characters < 100 or args.validation < 1:
        raise ValueError("Check character and validation budgets")
    index = PromptIndex({normalized(t) for t in evaluation_prompts()})
    held, samples = validation(args.source, index, args.validation)
    pilot = Tokenizer.from_file(str(args.tokenizer))
    vocab = pilot.get_vocab_size()
    args.output.mkdir(parents=True)
    report = dict(
        vocab=vocab, character_budget=args.characters, validation={k: describe(v) for k, v in samples.items()}, arms={}
    )
    for name, mix in (("pilot", None), ("story", {"story": 100}), ("mixed", MIX)):
        if mix:
            groups = training(args.source, index, held, {k: args.characters * n // 100 for k, n in mix.items()})
            tokenizer = fit((text for group in groups.values() for text in group), vocab)
            path = args.output / f"{name}.json"
            tokenizer.save(str(path))
            tokenizer = Tokenizer.from_file(str(path))
        else:
            groups, tokenizer, path = {}, pilot, args.tokenizer
        metrics = {k: measure(tokenizer, texts) for k, texts in samples.items()}
        report["arms"][name] = dict(
            tokenizer_sha256=digest(path), fit={k: describe(v) for k, v in groups.items()}, metrics=metrics
        )
        print(name, {k: v["tokens"] for k, v in metrics.items()}, flush=True)
    atomic_json(args.output / "report.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("packed/haru-v3"))
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--characters", type=int, default=2400000)
    p.add_argument("--validation", type=int, default=256)
    run(p.parse_args())
