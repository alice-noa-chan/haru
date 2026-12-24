"""Score the harness token pairs on a machine that only needs PyTorch."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import torch

from haru.answer_scores import score_answers
from haru.profiles import load_profile
from haru.reasoning_io import load_base
from haru.runtime import atomic_json


def request_hash(pairs):
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode()).hexdigest()


def validate(cache, model_hash, tokenizer_hash, pairs):
    if cache["model"] != model_hash or cache["tokenizer"] != tokenizer_hash:
        raise ValueError("Wrong checkpoint or tokenizer for these scores")
    if len(cache["scores"]) != len(pairs) or cache["requests"] != request_hash(pairs):
        raise ValueError("The ordered evaluation requests changed")
    for score, match in cache["scores"]:
        if not math.isfinite(score) or score > 0 or type(match) is not bool:
            raise ValueError("Invalid answer score")


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    model, _, binding = load_base(load_profile("sora"), args.model, args.tokenizer)
    with gzip.open(args.requests, "rt", encoding="utf8") as f:
        data = json.load(f)
    if data["tokenizer"] != binding["tokenizer_sha256"] or not data["pairs"]:
        raise ValueError("Empty requests or wrong tokenizer")
    pairs = data["pairs"]
    scores = score_answers(model.eval().to(args.device), pairs, args.batch_size)
    cache = dict(
        model=binding["base_sha256"],
        tokenizer=data["tokenizer"],
        requests=request_hash(pairs),
        scores=scores,
        batch_size=args.batch_size,
        device=args.device,
        torch=str(torch.__version__),
    )
    validate(cache, binding["base_sha256"], binding["tokenizer_sha256"], pairs)
    atomic_json(args.output, cache)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "tokenizer", "requests", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    run(p.parse_args())
