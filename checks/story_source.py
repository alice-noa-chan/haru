"""Scan all local story training and validation records before fitting a tokenizer."""

import argparse
import hashlib
import json
from pathlib import Path

from checks.story_overlap import evaluation_prompts, normalized, scan
from haru.runtime import atomic_json


def audit(source, prompts):
    """Keep validation fingerprints in memory and stream training records once."""
    validation = set()
    summary = dict(prompts=len(prompts))
    for split in ("val", "train"):
        stats = dict(repeated_validation=0, reserved=0, empty=0)
        path = source / f"story.{split}.jsonl"
        checksum = hashlib.sha256()

        def records():
            with path.open("rb") as stream:
                for line, data in enumerate(stream, 1):
                    checksum.update(data)
                    row = json.loads(data)
                    if (
                        row.get("split") != split
                        or row.get("source") != "story"
                        or not isinstance(row.get("text"), str)
                    ):
                        raise ValueError(f"Check the story record in {path.name} at line {line}")
                    text = row["text"]
                    key = normalized(text)
                    stats["empty"] += not key
                    stats["reserved"] += "<pad>" in text or "<eos>" in text
                    fingerprint = hashlib.sha256(key.encode()).digest()
                    stats["repeated_validation"] += fingerprint in validation
                    if split == "val":
                        validation.add(fingerprint)
                    yield text

        counts = scan(records(), prompts)
        if not counts["documents"]:
            raise ValueError(f"No story documents in {path.name}")
        summary[split] = dict(**counts, **stats, sha256=checksum.hexdigest())
    summary["clean"] = not any(
        summary[split][key]
        for split in ("val", "train")
        for key in ("affected_documents", "repeated_validation", "empty", "reserved")
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("packed/haru-v3"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh report path")
    report = audit(args.source, {normalized(text) for text in evaluation_prompts()})
    atomic_json(args.output, report)
    print(report)
    if not report["clean"]:
        raise SystemExit("Review the story source before preparing data")
