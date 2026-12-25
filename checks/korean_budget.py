"""Estimate training token counts from a uniform document sample per source."""

import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

from tokenizers import Tokenizer

from checks.korean_sources import SOURCES
from haru.reasoning_io import digest
from haru.runtime import atomic_json


def sample(path, info, size, rng):
    """Sample line numbers uniformly. Read and verify the complete file in one pass."""
    count = info["documents"]
    selected = set(rng.sample(range(count), min(count, size)))
    texts = []
    checksum = hashlib.sha256()
    lines = 0
    with path.open("rb") as stream:
        for number, line in enumerate(stream):
            checksum.update(line)
            lines += 1
            if number in selected:
                texts.append(json.loads(line)["text"].strip())
    if lines != count or checksum.hexdigest() != info["sha256"]:
        raise ValueError(f"Source changed after the audit: {path.name}")
    return texts


def estimate(values, population):
    """Estimate a population total and its sampling error without replacement."""
    n = len(values)
    if not 1 <= n <= population or (n == 1 and population > 1):
        raise ValueError("Use a census or at least two observations")
    error = 0 if n == population else population * statistics.stdev(values) * math.sqrt((1 - n / population) / n)
    return dict(total=round(population * statistics.mean(values)), standard_error=round(error))


def summarize(lengths, population):
    """Keep row counts and long documents separate from the number of tokens."""
    result = estimate(lengths, population)
    result["rows_256"] = estimate([(n + 255) // 256 for n in lengths], population)
    result["sample_over_2048"] = sum(n > 2048 for n in lengths)
    return result


def budget(args):
    audit = json.loads(args.audit.read_bytes())
    if audit.get("clean") is not True or set(audit["sources"]) != set(SOURCES) or args.size < 2:
        raise ValueError("Use a clean five-source audit and a sample size of at least two")
    tokenizers = {"pilot": Tokenizer.from_file(str(args.pilot)), "mixed": Tokenizer.from_file(str(args.mixed))}
    if len({tok.get_vocab_size() for tok in tokenizers.values()}) != 1:
        raise ValueError("Compare vocabularies of the same size")
    report = dict(
        audit_sha256=digest(args.audit),
        seed=args.seed,
        size=args.size,
        tokenizers=dict(pilot=digest(args.pilot), mixed=digest(args.mixed)),
        sources={},
    )
    rng = random.Random(args.seed)
    for name in SOURCES:
        info = audit["train"][name]
        root = args.rules if name == "rules" else args.source
        texts = sample(root / f"{name}.train.jsonl", info, args.size, rng)
        lengths = {}
        for key, tokenizer in tokenizers.items():
            lengths[key] = [
                len(row.ids) for i in range(0, len(texts), 64) for row in tokenizer.encode_batch(texts[i : i + 64])
            ]
        # The same sampled documents are paired, so estimate the uncertainty of the difference directly.
        difference = [b - a for a, b in zip(lengths["pilot"], lengths["mixed"], strict=True)]
        estimates = {k: summarize(v, info["documents"]) for k, v in lengths.items()}
        estimates["mixed_minus_pilot"] = estimate(difference, info["documents"])
        report["sources"][name] = dict(
            documents=info["documents"],
            sample=len(texts),
            estimates=estimates,
        )
        print(name, report["sources"][name]["estimates"], flush=True)
    report["totals"] = {}
    for key in ("pilot", "mixed", "mixed_minus_pilot"):
        entries = [r["estimates"][key] for r in report["sources"].values()]
        report["totals"][key] = dict(
            total=sum(e["total"] for e in entries),
            standard_error=round(math.sqrt(sum(e["standard_error"] ** 2 for e in entries))),
        )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("packed/haru-v3"))
    for name in ("rules", "audit", "pilot", "mixed", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--size", type=int, default=2048)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh report path")
    atomic_json(args.output, budget(args))
