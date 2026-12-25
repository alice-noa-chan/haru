"""Measure how much filtered text is lost when every window needs a full document segment."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from tokenizers import Tokenizer

from haru.runtime import atomic_json
from haru.v4_corpus import Filter, PromptIndex, accepted_documents
from haru.v4_segments import layout


def record(counts, tokens, length):
    # Appending EOS adds one target. The first token has no context, so these cancel.
    used = tokens // length * length
    counts["documents"] += 1
    counts["possible_targets"] += tokens
    counts["used_targets"] += used
    counts["documents_used"] += int(used > 0)
    counts["final_eos_targets"] += int(used > 0 and used == tokens)
    if length >= 64 and length % 64 == 0:
        for seg in layout(tokens, length):
            counts["bucket_positions"] += seg.width
            counts["bucket_overlap"] += seg.overlap
            counts["bucket_padding"] += seg.width - (seg.stop - seg.start)


def measure(paths, data, exclude):
    meta = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if [p.name for p in paths] != meta["sources"]:
        raise ValueError("Supply the original files in the same order")
    token_file = data / "tokenizer.json"
    if hashlib.sha256(token_file.read_bytes()).hexdigest() != meta["sha256"]["tokenizer.json"]:
        raise ValueError("Use the original tokenizer")
    tokenizer = Tokenizer.from_file(str(token_file))
    guard = Filter(PromptIndex.load(exclude))
    # Tokenizer fitting can read ahead of the last saved batch in a small pilot.
    total = meta["train"]["documents"] + meta["valid"]["documents"]
    stream = islice(accepted_documents(paths, guard, meta["limit_per_source"]), total)
    lengths = sorted({128, 256, 512, 1024, meta["length"]})
    stats = defaultdict(lambda: {length: Counter() for length in lengths})
    while batch := list(islice(stream, 256)):
        encoded = tokenizer.encode_batch([text for _, _, text in batch])
        for (source, split, _), row in zip(batch, encoded, strict=True):
            counts = stats[f"{paths[source].name}/{split}"]
            size = len(row.ids)
            for length in lengths:
                record(counts[length], size, length)
    field = "possible_targets" if meta.get("keep_endings") else "used_targets"
    actual = {f"{path.name}/{split}": 0 for path in paths for split in ("train", "valid")}
    actual.update({key: rows[meta["length"]][field] for key, rows in stats.items()})
    if actual != meta["source_tokens"] or guard.stats["accepted"] != total:
        raise ValueError("The replay did not reproduce the pilot token counts")
    return dict(sample=meta["sha256"], sources=dict(stats))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--exclude", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    atomic_json(args.output, measure(args.paths, args.data, args.exclude))


if __name__ == "__main__":
    main()
