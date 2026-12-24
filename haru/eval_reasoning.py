"""Compare reasoning budgets on the same held-out targets and paired English questions."""

import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.profiles import PILOTS, load_profile
from haru.reasoning_io import digest, load_base, load_review, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import SCHEDULE
from haru.v4_pilot import read_rows
from haru.v4_relations import encode_pair, metrics, pairs, score

SEED = 4821


def variants():
    yield "none", dict(effort="none")
    for path, effort in SCHEDULE:
        yield f"{path}-{effort}", dict(path=path, effort=effort)
    yield "hybrid-adaptive-xhigh", dict(path="hybrid", effort="xhigh", adaptive=True)


def compare_tokens(loss, correct, baseline):
    ref_loss, ref_correct = baseline
    return dict(
        tokens=loss.numel(),
        nll=loss.double().mean().item(),
        delta_nll=(loss.double() - ref_loss).mean().item(),
        correct=int(correct.sum()),
        fixes=int((correct & ~ref_correct).sum()),
        regressions=int((~correct & ref_correct).sum()),
    )


@torch.inference_mode()
def token_scores(model, rows, pad, options):
    device = next(model.parameters()).device
    losses = []
    correct = []
    for start in range(0, len(rows), 4):
        batch = torch.as_tensor(rows[start : start + 4].astype(np.int64), device=device)
        targets = batch[:, 1:]
        mask = targets != pad
        logits = model(batch[:, :-1], positions=mask, **options).float()
        losses.append(F.cross_entropy(logits, targets[mask], reduction="none").cpu())
        correct.append((logits.argmax(-1) == targets[mask]).cpu())
    loss = torch.cat(losses)
    if not loss.numel() or not torch.isfinite(loss).all():
        raise ValueError("Expected finite losses on real targets")
    return loss, torch.cat(correct)


def evaluate(args):
    if args.rows < 1 or args.pairs < 1 or args.output.exists():
        raise ValueError("Use positive sample sizes and a fresh report path")
    profile = load_profile(args.profile)
    tokenizer_path = args.data / "tokenizer.json"
    base, identity, binding = load_base(profile, args.base, tokenizer_path)
    meta = load_sample(profile, args.data, identity)
    model = load_review(base, binding, args.review).to(args.device).eval()
    valid = read_rows(args.data, meta, "valid")
    indices = np.random.default_rng(SEED).choice(len(valid), args.rows, replace=False)
    rows = valid[indices]
    questions = []
    if profile.key == "sora":
        tok = Tokenizer.from_file(str(tokenizer_path))
        for _, prompts, choices in pairs(args.pairs, SEED):
            questions.extend(encode_pair(tok, prompts, choices))
    results = {}
    for label, options in variants():
        values = token_scores(model, rows, meta.get("pad_id", -100), options)
        if label == "none":
            baseline = values
        record = compare_tokens(*values, baseline)
        if questions:
            scores = torch.cat([score(model, questions[i : i + 32], **options) for i in range(0, len(questions), 32)])
            if label == "none":
                reference = scores
            record["relations"] = metrics(scores, reference)
        results[label] = record
        print(label, round(record["delta_nll"], 6), record.get("relations", {}).get("strict"), flush=True)
    training = torch.load(args.review, map_location="cpu", weights_only=True)["training"]
    atomic_json(
        args.output,
        dict(
            binding=binding,
            review_sha256=digest(args.review),
            training=training,
            seed=SEED,
            rows=args.rows,
            device=args.device,
            results=results,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PILOTS, required=True)
    for name in ("base", "review", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=16, help="English pairs per task")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluate(parser.parse_args())


if __name__ == "__main__":
    main()
