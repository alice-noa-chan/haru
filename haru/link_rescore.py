"""Check candidate answer changes against an existing dense harness evaluation."""

import argparse
import gzip
import json
from pathlib import Path

from haru.answer_cache import validate
from haru.answer_scores import score_answers
from haru.link_audit import screen
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_reader
from haru.runtime import atomic_json


def apply_changes(scores, indices, before, after):
    updated = list(scores)
    error = 0.0
    changed = 0
    for i, (plain, _), (reviewed, match) in zip(indices, before, after, strict=True):
        error = max(error, abs(plain - scores[i][0]))
        if reviewed != plain or match != scores[i][1]:
            updated[i] = (reviewed, match)
            changed += 1
    if error > 0.001:
        raise ValueError("The CPU control diverged from the reference scores")
    return updated, changed, error


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    with gzip.open(args.requests, "rt", encoding="utf8") as f:
        data = json.load(f)
    cache = json.loads(args.scores.read_bytes())
    if "reader_sha256" in cache or data["tokenizer"] != digest(args.tokenizer):
        raise ValueError("Expected dense scores and the same tokenizer")
    pairs = data["pairs"]
    validate(cache, digest(args.base), data["tokenizer"], pairs)
    base, _, binding = load_base(load_profile("sora"), args.base, args.tokenizer)
    model = load_reader(base, binding, args.reader)
    candidates = set()
    audit = screen(model.reader, pairs, 512, affected=candidates)
    indices = sorted(candidates)
    subset = [pairs[i] for i in indices]
    before = score_answers(base, subset, 16)
    after = score_answers(model, subset, 16, reasoning={"effort": "xhigh"})
    scores, count, error = apply_changes(cache["scores"], indices, before, after)
    cache.update(
        scores=scores,
        reader_sha256=digest(args.reader),
        effort="xhigh",
        audit=audit,
        cpu_answers=len(indices),
        changed=count,
        max_cpu_difference=error,
        source_scores=digest(args.scores),
        rescore_device="cpu",
    )
    atomic_json(args.output, cache)
    print(audit, count, error)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("requests", "scores", "base", "reader", "tokenizer", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
