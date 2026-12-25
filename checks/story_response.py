"""Measure how a changed story fact moves the scores of two possible answers."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from checks.story_quality import score_cases, summarize
from haru.profiles import STORY_PROFILES, load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json


def response(scores, questions):
    """The second story reverses the right choice, so a positive shift favors both correct answers."""
    raw = summarize(scores)
    if questions.shape != (len(scores), 1, 2):
        raise ValueError("Expected one pair of question-only scores per story pair")
    adjusted = scores - questions
    control = summarize(adjusted)
    margins = scores[:, :, 0].double() - scores[:, :, 1].double()
    shift = (margins[:, 0] - margins[:, 1]) / 2
    return dict(
        raw=raw,
        toward=int((shift > 0).sum()),
        away=int((shift < 0).sum()),
        flat=int((shift == 0).sum()),
        mean_shift=float(shift.mean()),
        mean_abs_shift=float(shift.abs().mean()),
        mean_abs_midpoint=float(margins.mean(1).abs().mean()),
        minus_question=control,
    )


def measure(model, tokenizer, batch_size):
    model.eval()
    scores, groups = score_cases(model, tokenizer, batch_size)
    questions, _ = score_cases(model, tokenizer, batch_size, questions_only=True)
    return {key: response(scores[ids], questions[ids]) for key, ids in groups.items()}


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    profile = load_profile(args.profile)
    model, identity, binding = load_base(profile, args.base, args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    results = {"base": measure(model, tokenizer, args.batch)}
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["identity"] != identity or not 0 < state["completed"] < identity["updates"]:
            raise ValueError("Use a mid-run resume checkpoint from the same run")
        model.load_state_dict(state["model"])
        binding["resume_sha256"] = digest(args.resume)
        results[str(state["completed"])] = measure(model, tokenizer, args.batch)
        del state
    del model
    torch.manual_seed(identity["seed"])
    results["initial"] = measure(profile.build(), tokenizer, args.batch)
    for stage, stats in results.items():
        print(stage, stats["all"])
    atomic_json(
        args.output,
        dict(binding=binding, seed=identity["seed"], torch=str(torch.__version__), batch=args.batch, results=results),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--profile", choices=STORY_PROFILES, default="haru")
    run(parser.parse_args())
