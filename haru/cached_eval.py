"""Prepare zero-shot harness requests or replay verified answer scores locally."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from lm_eval import simple_evaluate
from tokenizers import Tokenizer

from haru.answer_cache import validate
from haru.profiles import load_profile
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_eval import TASKS, PilotLM


class RequestsReady(Exception):
    """Stop the harness before computing metrics when only exporting inputs."""


class CachedLM(PilotLM):
    def __init__(self, tokenizer, output, cache=None, model_hash=None):
        super().__init__(load_profile("sora").build(), Tokenizer.from_file(str(tokenizer)))
        self.token_hash = digest(tokenizer)
        self.output = output
        self.cache = cache
        self.model_hash = model_hash
        self.used = False

    def _loglikelihood_tokens(self, requests, **kwargs):
        if self.used or not requests:
            raise ValueError("Expected a single nonempty set of multiple-choice requests")
        self.used = True
        pairs = [(prefix, answer) for _, prefix, answer in requests]
        if self.cache is None:
            with gzip.open(self.output, "xt", encoding="utf8", compresslevel=3) as f:
                json.dump(dict(tokenizer=self.token_hash, pairs=pairs), f, separators=(",", ":"))
            raise RequestsReady
        validate(self.cache, self.model_hash, self.token_hash, pairs)
        return [tuple(pair) for pair in self.cache["scores"]]


def outcomes(samples):
    records = sorted(samples, key=lambda item: item["doc_id"])
    if not records or [r["doc_id"] for r in records] != list(range(len(records))):
        raise ValueError("Expected consecutive question IDs")
    keys = [[s["doc_hash"], s["prompt_hash"], s["target_hash"]] for s in records]
    hits = [s["acc_norm"] for s in records]
    if any(value not in (0, 1) for value in hits):
        raise ValueError("Expected binary normalized accuracy")
    return dict(
        items=hashlib.sha256(json.dumps(keys).encode()).hexdigest(), correct="".join(str(int(value)) for value in hits)
    )


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if bool(args.model) != bool(args.scores):
        raise ValueError("Supply both a model and scores for replay")
    cache = json.loads(args.scores.read_bytes()) if args.scores else None
    lm = CachedLM(args.tokenizer, args.output, cache, digest(args.model) if args.model else None)
    try:
        report = simple_evaluate(model=lm, tasks=list(TASKS), num_fewshot=0, limit=args.limit, log_samples=True)
    except RequestsReady:
        return
    if not lm.used or cache is None:
        raise ValueError("The harness did not request cached scores")
    checks = {task: outcomes(report["samples"][task]) for task in TASKS}
    for task, row in checks.items():
        hits = row["correct"]
        if (
            len(hits) != report["n-samples"][task]["effective"]
            or abs(hits.count("1") / len(hits) - report["results"][task]["acc_norm,none"]) > 1e-10
        ):
            raise ValueError("Per-question results disagree with the harness")
    metadata = {k: v for k, v in cache.items() if k != "scores"}
    atomic_json(
        args.output,
        dict(
            settings=metadata,
            limit=args.limit,
            num_fewshot=0,
            context=lm.context,
            results=report["results"],
            n_samples=report["n-samples"],
            outcomes=checks,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--scores", type=Path)
    p.add_argument("--limit", type=int)
    run(p.parse_args())
