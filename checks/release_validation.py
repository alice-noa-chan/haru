"""Measure the selected Korean checkpoint on validation rows withheld from selection."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from checks.main_story import HARU_HASHES, LARGE_HASHES
from haru.profiles import load_profile, verify_profile_data
from haru.runtime import atomic_json
from haru.story_batches import trim_right
from haru.v4_pilot import read_rows, target_counts, verify_sample


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def expected_updates(profile, windows, identity, report):
    steps = windows // 64
    origin = identity.get("continuation")
    if origin != report.get("continuation"):
        raise ValueError("Continuation metadata differs from the report")
    if origin is None:
        return steps
    from checks.continue_large import PARENT

    if profile != "haru_large" or origin != dict(
        parent_sha256=PARENT, previous_updates=steps, extra_passes=2, gate="channel"
    ):
        raise ValueError("Unexpected Large continuation origin")
    return 2 * steps


def selected(profile, root, folder):
    product = load_profile(profile)
    meta = json.loads((root / "manifest.json").read_bytes())
    report = json.loads((folder / "report.json").read_bytes())
    expected = HARU_HASHES if profile == "haru" else LARGE_HASHES
    verify_profile_data(product, meta, verify_sample(root, meta))
    if meta["sha256"] != expected or report["sample_sha256"] != expected or report["source"] != meta:
        raise ValueError("Training and validation must use the screened files")
    state = torch.load(folder / "best.pt", weights_only=True, map_location="cpu", mmap=True)
    identity = state["identity"]
    if (
        identity["product"] != product.identity()
        or report["product"] != product.identity()
        or state["config"] != asdict(product.config)
        or identity["config"] != state["config"]
        or report["config"] != state["config"]
        or identity["hashes"] != expected
        or state["tokenizer_sha256"] != expected["tokenizer.json"]
    ):
        raise ValueError("Wrong product, architecture or tokenizer")
    if (
        state["completed"] != report["monitor"]["best_update"]
        or state["validation_nll"] != report["monitor"]["best_nll"]
        or identity["updates"] != report["updates"]
        or report["updates"] != expected_updates(profile, meta["train"]["windows"], identity, report)
        or identity["order"] != report["order_sha256"]
        or identity.get("distillation") != report.get("distillation")
        or report["validation_rows"] != 1024
    ):
        raise ValueError("Run and selected checkpoint do not agree")
    model = product.build()
    if "continuation" in identity:
        from haru.story_continuation import restore_gate

        restore_gate(model, identity)
    model.load_state_dict(state["model"], strict=True)
    if sum(p.numel() for p in model.parameters()) != report["parameters"]:
        raise ValueError("The parameter count changed")
    return model.eval(), meta, report


def load_run(name):
    """Keep experiments separate even when they share a base profile."""
    student = name == "haru_student"
    continued = name == "haru_large_epoch3"
    profile = {"haru_student": "haru", "haru_large_epoch3": "haru_large"}.get(name, name)
    folder = Path("runs") / {"haru_student": "haru-student", "haru_large_epoch3": "haru_large-epoch3"}.get(
        name, name + "-main"
    )
    data = Path("runs/haru-v4-screened" if profile == "haru" else "runs/haru-screened")
    model, meta, report = selected(profile, data, folder)
    if student != ("distillation" in report):
        raise ValueError("Do not interchange the ordinary Haru and the distilled student")
    if continued != ("continuation" in report):
        raise ValueError("Do not interchange the original and continued Large runs")
    if student:
        from checks.student_story import TEACHER_SHA

        if report["distillation"]["teacher_sha256"] != TEACHER_SHA:
            raise ValueError("Unexpected student teacher")
    return model, meta, report, data, folder


@torch.inference_mode()
def metric(model, rows, batch_size=64):
    device = model.embedding.weight.device
    nll = 0.0
    tokens = 0
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        counts = target_counts(chunk, 0)
        ids = torch.tensor(trim_right(chunk, counts), device=device, dtype=torch.long)
        labels = ids[:, 1:].reshape(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            scores = model(ids[:, :-1]).flatten(0, 1)
            loss = F.cross_entropy(scores, labels, ignore_index=0)
        weight = int(counts.sum())
        nll += float(loss) * weight
        tokens += weight
    if not tokens or not math.isfinite(nll):
        raise ValueError("Empty or nonfinite validation result")
    return dict(rows=len(rows), targets=tokens, nll=nll / tokens, perplexity=math.exp(nll / tokens))


def score_split(model, rows, split, expected):
    selection = metric(model, rows[:split])
    reserved = metric(model, rows[split:])
    if not math.isclose(selection["nll"], expected, rel_tol=0.002, abs_tol=0.002):
        raise ValueError("Could not reproduce the validation score")
    return dict(selection=selection, reserved=reserved)


def compare_epochs(model, folder, rows, report, result):
    """Score fixed endpoints after selection and switch off only the final correction."""
    steps = report["continuation"]["previous_updates"]
    boundary = next(row for row in report["history"] if row["updates"] == steps)
    split = report["validation_rows"]
    best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True, mmap=True)
    identity = best["identity"]
    scores = {}
    for name, file, step, nll in (
        ("epoch2", "epoch2.pt", steps, boundary["nll"]),
        ("epoch3", "model.pt", 2 * steps, report["final_nll"]),
    ):
        path = folder / file
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (
            state["identity"] != identity
            or state["completed"] != step
            or state["config"] != identity["config"]
            or state["tokenizer_sha256"] != identity["hashes"].get("tokenizer.json")
        ):
            raise ValueError("Mismatched epoch checkpoint")
        model.load_state_dict(state["model"], strict=True)
        if step == result["selected_update"]:
            if any(not torch.equal(v, state["model"][k]) for k, v in best["model"].items()):
                raise ValueError("Selected weights differ at the same step")
            score = dict(selection=result["selection"], reserved=result["reserved"])
        else:
            score = score_split(model, rows, split, nll)
        scores[name] = dict(checkpoint_sha256=sha256(path), update=step, **score)
    last = model.blocks[-1]
    gate = last.gate_update
    if gate is None:
        raise ValueError("Expected the trained channel gate")
    try:
        last.gate_update = None
        scores["epoch3_without_gate"] = dict(reserved=metric(model, rows[split:]))
    finally:
        last.gate_update = gate
    return scores


def evaluate(profile, folder, root, device, *, epochs=False):
    model, meta, report = selected(profile, root, folder)
    rows = read_rows(root, meta, "valid")
    if len(rows) != meta["valid"]["documents"] or np.count_nonzero(rows[:, 1:]) != meta["valid"]["tokens"]:
        raise ValueError("Use one complete window per validation story")
    model.to(device)
    result = dict(
        profile=profile,
        checkpoint_sha256=sha256(folder / "best.pt"),
        selected_update=report["monitor"]["best_update"],
        **score_split(model, rows, report["validation_rows"], report["monitor"]["best_nll"]),
        precision="bf16" if device == "cuda" else "float32",
    )
    if epochs:
        result["epochs"] = compare_epochs(model, folder, rows, report, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=["haru", "haru_large"])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--continuation", action="store_true")
    args = p.parse_args()
    if args.continuation and args.profile != "haru_large":
        p.error("Only Large has a three-epoch run")
    folder = Path("runs") / (args.profile + "-main")
    if args.continuation:
        folder = Path("runs/haru_large-epoch3")
    root = Path("runs/haru-v4-screened" if args.profile == "haru" else "runs/haru-screened")
    result = evaluate(
        args.profile, folder, root, args.device, epochs=args.continuation and (folder / "epoch2.pt").is_file()
    )
    atomic_json(folder / "validation.json", result)
    print(result)
