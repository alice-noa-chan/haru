"""Prepare the unused high-scoring documents from the local FineWeb-Edu shard."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from itertools import islice
from pathlib import Path

from pyarrow.parquet import ParquetFile
from tokenizers import Tokenizer

from haru.profiles import SORA_PILOT
from haru.reasoning_io import digest
from haru.recent_data import LENGTH, SNAPSHOT, host_split, write_windows
from haru.runtime import atomic_json
from haru.v4_corpus import Filter, PromptIndex
from haru.v4_data import documents
from haru.v4_pilot import verify_sample

FINEWEB = "b1ba7b2ce4cb5ea6ef42dca40263eabb85f37700d01693a68e9b30a31d78e871"
NURI = "32dfb5378139e08474bf3a30a1f0faf2605dd272463acbae836f722bec9d201e"


def selected(path, skip, stats):
    fields = ["text", "url", "dump", "int_score", "language_score", "language"]
    for batch in ParquetFile(path).iter_batches(columns=fields, batch_size=512):
        if skip >= len(batch):
            skip -= len(batch)
            continue
        for row in batch.slice(skip).to_pylist():
            if row["language"] != "en" or row["int_score"] < 4 or row["language_score"] < 0.9:
                continue
            try:
                host_split(row["url"])
            except ValueError:
                stats["invalid_url"] += 1
                continue
            stats[row["dump"]] += 1
            yield row
        skip = 0


def prior_windows(root, hashes):
    for split in ("train", "valid"):
        with (root / f"{split}.bin").open("rb") as stream:
            while block := stream.read((LENGTH + 1) * 2):
                if len(block) != (LENGTH + 1) * 2:
                    raise ValueError("Partial reference window")
                hashes.add(hashlib.sha256(block).digest())


def seed_filter(guard, nuri, fineweb, counts):
    # The original preparation interleaved two equally long prefixes.
    consumed = sum(counts.values())
    if consumed % 2:
        raise ValueError("Expected equal pilot prefixes")
    pairs = zip(documents(nuri), documents(fineweb))
    for left, right in islice(pairs, consumed // 2):
        guard.accept(left)
        guard.accept(right)
    if dict(guard.stats) != counts:
        raise ValueError("Could not reproduce the original document filter")
    return consumed // 2


def run(args):
    if digest(args.nuri) != NURI or digest(args.fineweb) != FINEWEB or digest(args.source) != SNAPSHOT:
        raise ValueError("Use the original Nuri, FineWeb and June sources")
    pilot = json.loads((args.pilot / "manifest.json").read_bytes())
    recent = json.loads((args.recent / "manifest.json").read_bytes())
    if verify_sample(args.pilot, pilot) != SORA_PILOT or recent["source_sha256"] != SNAPSHOT:
        raise ValueError("Unexpected base samples")
    if verify_sample(args.recent, recent)["tokenizer.json"] != SORA_PILOT["tokenizer.json"]:
        raise ValueError("Tokenizer mismatch")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    index = PromptIndex.load(args.exclude)
    guard = Filter(index)
    skip = seed_filter(guard, args.nuri, args.fineweb, pilot["filter_counts"])
    print("Verified pilot rows per source", skip, flush=True)
    for text in documents(args.source):
        guard.accept(text)
    guard.stats.clear()
    hashes = set()
    for folder in (args.pilot, args.recent):
        prior_windows(folder, hashes)
    tokfile = args.pilot / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokfile))
    selected_counts = Counter()
    rows = selected(args.fineweb, skip, selected_counts)
    stats = write_windows(rows, tok, guard, output, window_hashes=hashes)
    shutil.copyfile(tokfile, output / "tokenizer.json")
    manifest = dict(
        **stats,
        profile="sora",
        length=LENGTH,
        vocab=tok.get_vocab_size(),
        source_sha256=FINEWEB,
        skipped_source_rows=skip,
        selected_by_dump=dict(selected_counts),
        reference_rows=dict(index.counts),
        prior_samples=[digest(p / "manifest.json") for p in (args.pilot, args.recent)],
        sha256={name: digest(output / name) for name in SORA_PILOT},
    )
    atomic_json(output / "manifest.json", manifest)
    print(manifest["train"], manifest["valid"], manifest["skipped"], manifest["filter_counts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("nuri", "fineweb", "source", "pilot", "recent", "exclude", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
