"""Prepare document-isolated English research windows with public-task overlap checks."""

import argparse
import hashlib
import json
import re
from collections import Counter
from itertools import chain, islice, zip_longest
from pathlib import Path

import numpy as np

from haru.profiles import ENGLISH_PROFILES, load_profile
from haru.runtime import atomic_json
from haru.v4_data import documents, fit, windows

TASK_FIELDS = {"data": "ctx", "piqa": "goal", "ARC-Easy": "question", "ARC-Challenge": "question"}


def words(text):
    return re.findall("[a-z0-9]+", text.lower())


class PromptIndex:
    """Match any eight consecutive words, or a whole shorter question."""

    def __init__(self):
        self.spans = {}
        self.counts = Counter()

    def add(self, text):
        tokens = words(text)
        size = min(8, len(tokens))
        if size < 3:
            return
        spans = self.spans.setdefault(size, set())
        for i in range(len(tokens) - size + 1):
            spans.add(tuple(tokens[i : i + size]))

    def matches(self, tokens):
        for size, spans in self.spans.items():
            if any(tuple(tokens[i : i + size]) in spans for i in range(len(tokens) - size + 1)):
                return True
        return False

    @classmethod
    def load(cls, root):
        from pyarrow.parquet import ParquetFile

        index = cls()
        for task, field in TASK_FIELDS.items():
            for split in ["validation", "test"]:
                path = root / f"{task}-{split}.parquet"
                for batch in ParquetFile(path).iter_batches(columns=[field], batch_size=1024):
                    for prompt in batch.column(0).to_pylist():
                        index.add(prompt)
                        index.counts[path.name] += 1
                if not index.counts[path.name]:
                    raise ValueError(f"Empty reference set: {path}")
        return index


def fingerprint(tokens):
    return hashlib.blake2b(" ".join(tokens).encode(), digest_size=16).digest()


class Filter:
    def __init__(self, index):
        self.index = index
        self.seen = set()
        self.samples = set()
        self.stats = Counter()

    def accept(self, text):
        if not text or len(text) > 100000:
            self.stats["invalid_length"] += 1
            return None
        tokens = words(text)
        if len(tokens) < 48:
            self.stats["short"] += 1
            return None
        key = fingerprint(tokens)
        if key in self.seen:
            self.stats["duplicate"] += 1
            return None
        offsets = (0, (len(tokens) - 16) // 2, len(tokens) - 16)
        anchors = [fingerprint(tokens[i : i + 16]) for i in offsets]
        if sum(a in self.samples for a in anchors) >= 2:
            self.stats["similar"] += 1
            return None
        if self.index.matches(tokens):
            self.stats["prompt_overlap"] += 1
            return None
        self.seen.add(key)
        self.samples.update(anchors)
        self.stats["accepted"] += 1
        return "valid" if key[0] < 5 else "train"


def accepted_documents(paths, guard, limit):
    streams = [islice(documents(p), limit) for p in paths]
    for group in zip_longest(*streams):
        for source, text in enumerate(group):
            if text is None:
                continue
            split = guard.accept(text)
            if split:
                yield source, split, text.strip()


def write_windows(writer, tok, texts, length, keep_endings):
    """Bound temporary memory even when a batch contains many long documents."""
    stream = windows(tok, texts, length, keep_endings=keep_endings)
    count = targets = 0
    while rows := list(islice(stream, 1024)):
        block = np.asarray(rows, dtype="<u2")
        block.tofile(writer)
        count += len(rows)
        targets += int(np.count_nonzero(block[:, 1:])) if keep_endings else len(rows) * length
    return count, targets


def prepare(paths, exclude, out, limit, goal, length, vocab, *, keep_endings=False, profile="sora"):
    if profile not in ENGLISH_PROFILES:
        raise ValueError("Choose an English profile")
    config = load_profile(profile).config
    if vocab is None:
        vocab = config.vocab
    if profile != "sora" and (vocab != config.vocab or length > config.context):
        raise ValueError("Check the large profile vocabulary and context length")
    if min(limit, goal, length) < 1 or not 258 <= vocab <= 65536:
        raise ValueError("Invalid sample or vocabulary size")
    out.mkdir(parents=True, exist_ok=False)
    index = PromptIndex.load(exclude)
    guard = Filter(index)
    stats = Counter()

    stream = accepted_documents(paths, guard, limit)
    sample = list(islice(stream, 6000))
    tok = fit([s for _, split, s in sample if split == "train"], vocab)
    tok.save(str(out / "tokenizer.json"))
    stream = chain(sample, stream)
    counts = Counter()
    meta = {
        "profile": profile,
        "length": length,
        "vocab": vocab,
        "sources": [p.name for p in paths],
        "reference_rows": dict(index.counts),
    }
    if keep_endings:
        meta.update(keep_endings=True, balance_tails=True, pad_id=tok.token_to_id("<pad>"))
    with (out / "train.bin").open("wb") as train, (out / "valid.bin").open("wb") as valid:
        while counts["train_tokens"] < goal:
            batch = list(islice(stream, 512))
            if not batch:
                break
            for source, path in enumerate(paths):
                for split, writer in (("train", train), ("valid", valid)):
                    texts = [s for i, k, s in batch if i == source and k == split]
                    size, targets = write_windows(writer, tok, texts, length, keep_endings)
                    stats[f"{path.name}/{split}"] += targets
                    counts[split] += size
                    counts[split + "_tokens"] += targets
                    counts[split + "_docs"] += len(texts)
            if counts["train"] // 10000 != meta.get("progress"):
                meta["progress"] = counts["train"] // 10000
                print(counts["train_tokens"], dict(guard.stats), flush=True)
    meta.pop("progress", None)
    for split in ("train", "valid"):
        if not counts[split]:
            raise ValueError("Both splits need complete windows")
        meta[split] = {
            "windows": counts[split],
            "tokens": counts[split + "_tokens"],
            "documents": counts[split + "_docs"],
        }
    meta.update(filter_counts=dict(guard.stats), source_tokens=dict(stats), target=goal, limit_per_source=limit)
    meta["sha256"] = {}
    for name in ["train.bin", "valid.bin", "tokenizer.json"]:
        with (out / name).open("rb") as f:
            meta["sha256"][name] = hashlib.file_digest(f, "sha256").hexdigest()
    atomic_json(out / "manifest.json", meta)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path)
    p.add_argument("--exclude", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=250000)
    p.add_argument("--tokens", type=int, default=105000000)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--profile", choices=ENGLISH_PROFILES, default="sora")
    p.add_argument("--vocab", type=int, help="Defaults to the selected profile vocabulary")
    p.add_argument(
        "--keep-endings", action="store_true", help="Keep short documents and the final EOS of every document"
    )
    args = p.parse_args()
    report = prepare(
        args.paths,
        args.exclude,
        args.output,
        args.limit,
        args.tokens,
        args.length,
        args.vocab,
        keep_endings=args.keep_endings,
        profile=args.profile,
    )
    print(json.dumps(report))
