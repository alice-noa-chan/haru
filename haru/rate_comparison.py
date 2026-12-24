"""Compare Sora learning curves and matched zero-shot questions at two rates."""

import argparse
import json
import math
from pathlib import Path

from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_target import SAMPLES, gap


def learning_curve(old, new):
    for key in (
        "seed",
        "config",
        "sample_sha256",
        "order_sha256",
        "parameters",
        "review_every",
        "warmup",
        "muon_lr",
        "batch",
        "updates",
        "validation_rows",
        "tokens",
        "precision",
        "backend",
        "torch",
        "initial_nll",
    ):
        if old[key] != new[key]:
            raise ValueError(f"Different pilot setting or initial loss for {key}")
    if (old["lr"], new["lr"]) != (0.0008, 0.0012):
        raise ValueError("Expected the historical rate first and the higher rate second")

    def losses(report):
        rows = report["history"]
        if [r["updates"] for r in rows] != list(range(320, report["updates"], 320)):
            raise ValueError("Missing or unordered intermediate evaluation")
        return [r["nll"] for r in rows] + [report["final_nll"]]

    steps = [r["updates"] for r in old["history"]] + [old["updates"]]
    result = []
    for step, a, b in zip(steps, losses(old), losses(new), strict=True):
        if not all(math.isfinite(n) and n >= 0 for n in (a, b)):
            raise ValueError("Invalid validation loss")
        result.append(dict(step=step, baseline=a, candidate=b, delta=b - a))
    return result


def changes(before, after):
    if not before or set(before + after) - {"0", "1"}:
        raise ValueError("Use nonempty binary correctness strings")
    fixed = lost = 0
    for a, b in zip(before, after, strict=True):
        fixed += b > a
        lost += a > b
    # Condition on the number of questions for which correctness changed.
    n = fixed + lost
    tail = sum(math.comb(n, i) for i in range(min(fixed, lost) + 1))
    return dict(
        items=len(before),
        baseline=before.count("1"),
        candidate=after.count("1"),
        fixed=fixed,
        lost=lost,
        exact_p=min(1.0, 2 * tail / (2**n)),
    )


def compare(old, new, baseline, candidate, target):
    curve = learning_curve(old, new)
    for k in ("requests", "tokenizer", "device", "torch", "batch_size"):
        if baseline["settings"][k] != candidate["settings"][k]:
            raise ValueError(f"Different scoring setting for {k}")
    for run, report in ((old, baseline), (new, candidate)):
        if report["limit"] is not None or report["num_fewshot"] != 0 or report["context"] != 512:
            raise ValueError("Expected all zero-shot questions with context 512")
        if run["sample_sha256"]["tokenizer.json"] != report["settings"]["tokenizer"]:
            raise ValueError("The pilot and evaluation tokenizer must match")
        if run["model_sha256"] != report["settings"]["model"]:
            raise ValueError("Evaluation belongs to another checkpoint")
    scores = {}
    for task, size in SAMPLES.items():
        a, b = (r["outcomes"][task] for r in (baseline, candidate))
        if not a["items"] or a["items"] != b["items"]:
            raise ValueError("Different questions or answers")
        for row, report in ((a, baseline), (b, candidate)):
            hits = row["correct"]
            if len(hits) != size or abs(hits.count("1") / size - report["results"][task]["acc_norm,none"]) > 1e-10:
                raise ValueError("Inconsistent per-item accuracy")
        scores[task] = changes(a["correct"], b["correct"])
    return dict(
        seed=old["seed"],
        curve=curve,
        questions=scores,
        baseline=gap(baseline, target),
        candidate=gap(candidate, target),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new", "baseline", "candidate", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--target", type=float, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    pilots = []
    for folder in (args.old, args.new):
        report = json.loads((folder / "report.json").read_bytes())
        report["model_sha256"] = digest(folder / "model.pt")
        pilots.append(report)
    scores = [json.loads(path.read_bytes()) for path in (args.baseline, args.candidate)]
    atomic_json(args.output, compare(*pilots, *scores, args.target))
