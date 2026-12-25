"""Measure five review depths on identical Korean stories and counterfactual questions."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from checks.haru_family import CURRENT, LEGACY, OUT, continuation_batches, paired, panel, sha256
from checks.prompt_compare import prepare
from checks.story_quality import cases, summarize
from haru.architecture.reasoning import EFFORTS
from haru.runtime import atomic_json


@torch.inference_mode()
def depth_losses(review, requests, batch_size=8):
    """Share prefix computation and read out each fixed-depth state once."""
    levels = {steps: key for key, steps in EFFORTS.items()}
    result = {key: np.zeros(len(requests)) for key in EFFORTS}
    if review.training or not requests or batch_size < 1:
        raise ValueError("Use a frozen evaluation model, requests and a positive batch")
    for indices, ids, keep in continuation_batches(requests, batch_size):
        anchor, draft, rope = review.draft_state(ids[:, :-1])

        def measure(state, depth):
            logits = review.base.readout(state, rope, positions=keep)
            loss = F.cross_entropy(logits.float(), ids[:, 1:][keep], reduction="none")
            totals = torch.zeros_like(keep, dtype=torch.float32)
            totals[keep] = loss
            result[levels[depth]][indices] = totals.sum(1, dtype=torch.float64).numpy()

        measure(draft, 0)
        states = review.refinements(anchor, draft, rope, max(levels), "hybrid", False)
        for depth, (state, *_) in enumerate(states, 1):
            if depth in levels:
                measure(state, depth)
    if any(not np.isfinite(x).all() or (x <= 0).any() for x in result.values()):
        raise ValueError("Missing or invalid review loss")
    return result


def digest(texts):
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()


def select_stories(texts):
    indices = np.random.default_rng(2026).choice(len(texts), 64, replace=False)
    return indices, [texts[i] for i in indices]


def baseline(name, texts, indices):
    data = json.loads((OUT / f"{name}.json").read_bytes())
    row = data["story"]
    if data["name"] != name or row["digest"] != digest(texts) or len(row["bits"]) != len(texts):
        raise ValueError("Mismatched reference stories")
    bits, chars = (np.array(row[key])[indices] for key in ("bits", "characters"))
    return dict(
        weights=data["weights_sha256"], questions=data["questions"], bpc=float(bits.sum() / chars.sum()), bits=bits
    )


def compare(name, texts, indices, samples):
    _, review, codec, info = prepare(name, True)
    questions = [codec.split(p, p + " " + c) for *_, prompts, choices in cases() for p in prompts for c in choices]
    stories = [codec.split(s.partition(" ")[0], s) for s in samples]
    chars = [len(s) - len(s.partition(" ")[0]) for s in samples]
    scores = depth_losses(review, questions + stories)
    offsets = [len(ids) - start for ids, start in questions]
    rows = {}
    for key, values in scores.items():
        means = -values[: len(questions)] / offsets
        q = summarize(torch.tensor(means).reshape(-1, 2, 2))
        bits = values[len(questions) :] / math.log(2)
        score = dict(digest=digest(samples), characters=chars, bits=bits.tolist())
        if key == "none":
            ref = score
            if name != "haru_large_epoch3":
                old = baseline(name, texts, indices)
                if (
                    old["weights"] != info["weights"]
                    or old["questions"] != q
                    or not np.allclose(old["bits"], bits, rtol=2e-5)
                ):
                    raise ValueError("Could not reproduce base scores")
        rows[key] = dict(passes=EFFORTS[key], questions=q, bpc=float(bits.sum() / sum(chars)), **paired(score, ref))
        print(name, key, q["correct"], q["strict"], rows[key]["bpc"], flush=True)
    return dict(**info, tokenizer=sha256(codec.path), metrics=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    texts = panel("story")
    indices, samples = select_stories(texts)
    report = dict(
        panel_sha256=digest(texts),
        sample_sha256=digest(samples),
        stories=len(samples),
        seed=2026,
        legacy={},
        current={},
    )
    for name in LEGACY:
        old = baseline(name, texts, indices)
        old.pop("bits")
        report["legacy"][name] = old
    for name in ("haru_large_epoch3", "haru_large", "haru", "haru_student"):
        report["current"][name] = compare(name, texts, indices, samples)
        atomic_json(args.output / "scores.json", report)
    if set(report["current"]) != set(CURRENT):
        raise ValueError("Missing a v4 checkpoint")
    a, b = (report["current"][name]["training"] for name in ("haru_large", "haru_large_epoch3"))
    if any(a[k] != b[k] for k in a):
        raise ValueError("Large reviewers need identical fit settings and training windows")


if __name__ == "__main__":
    main()
