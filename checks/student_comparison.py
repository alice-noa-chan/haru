"""Compare the ordinary and distilled Haru runs without using their training losses."""

import json
from pathlib import Path

import numpy as np

from checks.release_validation import load_run
from haru.export_story import validation_metrics
from haru.runtime import atomic_json

MATCH = (
    "product",
    "parameters",
    "config",
    "sample_sha256",
    "order_sha256",
    "batch",
    "story_microbatch",
    "updates",
    "tokens",
    "warmup",
    "lr",
    "muon_lr",
    "cosine_end",
    "validation_rows",
    "seed",
    "torch",
    "precision",
    "backend",
    "trim_validation",
)


def curve(ordinary, student):
    for field in MATCH:
        if ordinary[field] != student[field]:
            raise ValueError(f"Control mismatch: {field}")
    if "distillation" in ordinary or "distillation" not in student:
        raise ValueError("Use an ordinary control and a distilled student")
    if abs(ordinary["initial_nll"] - student["initial_nll"]) > 1e-5:
        raise ValueError("Initial validation scores differ")
    points = []
    for a, b in zip(
        [*ordinary["history"], ordinary["monitor"]["final"]],
        [*student["history"], student["monitor"]["final"]],
        strict=True,
    ):
        if a["updates"] != b["updates"] or not np.isfinite([a["nll"], b["nll"]]).all():
            raise ValueError("Expected matching validation checkpoints")
        points.append(dict(update=a["updates"], ordinary=a["nll"], student=b["nll"], delta=b["nll"] - a["nll"]))
    return points


def compare():
    results = {}
    reports = []
    for key, name in (("ordinary", "haru"), ("student", "haru_student")):
        _, _, run, _, folder = load_run(name)
        metrics = validation_metrics(folder, run)
        reports.append(run)
        results[key] = dict(
            checkpoint_sha256=metrics["checkpoint_sha256"],
            selected_update=metrics["selected_update"],
            reserved=metrics["reserved"],
            fact_pairs=metrics["fact_reversals"],
            training_seconds=run["seconds"],
            targets_per_second=run["tokens_per_second"],
            peak_allocated_bytes=run["peak_allocated_bytes"],
        )
    base, student = reports
    points = curve(base, student)
    a, b = (results[key]["reserved"] for key in ("ordinary", "student"))
    if a["targets"] != b["targets"]:
        raise ValueError("The held-out target counts differ")
    return dict(
        **results,
        matched={key: base[key] for key in MATCH},
        distillation=student["distillation"],
        initial_nll=base["initial_nll"],
        checkpoints=points,
        student_lower_nll=sum(p["delta"] < 0 for p in points),
        student_minus_ordinary_nll=b["nll"] - a["nll"],
        perplexity_change_percent=100 * (b["perplexity"] / a["perplexity"] - 1),
        training_time_ratio=student["seconds"] / base["seconds"],
    )


if __name__ == "__main__":
    result = compare()
    atomic_json(Path("results/haru_student_comparison.json"), result)
    print(json.dumps({k: result[k] for k in ("student_lower_nll", "perplexity_change_percent", "training_time_ratio")}))
