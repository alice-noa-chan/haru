"""Score two disjoint question samples using fixed context review weights."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.architecture.recurrence import observe, target_probability
from haru.context_measure import load_heads
from haru.gate_transfer import TASKS, answer_positions, evaluate_batches, questions
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json


@torch.inference_mode()
def score_batch(base, heads, rows, *, prompt_only=False):
    tokens, r, pos = answer_positions(rows)
    seen, _ = observe(base, tokens[:, :-1], (r, pos))
    if prompt_only:
        boundaries = torch.tensor([row[1] for row in rows])
        seen = seen.before(boundaries[r, None])
    gold = tokens[r, pos + 1]
    dense = seen.draft.gather(1, gold[:, None]).flatten()

    def total(logp):
        return torch.zeros(len(rows)).scatter_add_(0, r, logp), int((logp != dense).sum())

    results = {"dense": total(dense)}
    for name, head in heads.items():
        weights = head.weights(seen)
        likelihood = target_probability(seen, weights, gold)
        results[name] = total(likelihood.clamp_min(1e-30).log())
        if name == "both":
            results["quarter"] = total(torch.lerp(dense.exp(), likelihood, 0.25).clamp_min(1e-30).log())
    return results, len(r)


def run(args):
    path = args.output / ("prompt-questions.json" if args.prompt_only else "questions.json")
    if path.exists():
        raise FileExistsError(path)
    tokfile = args.data / "tokenizer.json"
    base, _, binding = load_base(load_profile("sora"), args.base, tokfile)
    heads, fit = load_heads(args.output, binding)
    base.eval()
    tok = Tokenizer.from_file(str(tokfile))
    report = dict(binding=binding, heads=fit["heads"], prompt_only=args.prompt_only, samples={})
    for label, count in (("initial", 160), ("repeat", 128)):
        tasks = {}
        for key in TASKS:
            data = args.exclude / f"{key}-validation.parquet"
            samples = list(questions(key, data, count, confirm=label == "repeat"))
            result = evaluate_batches(
                tok, samples, lambda rows: score_batch(base, heads, rows, prompt_only=args.prompt_only)
            )
            for value in result["results"].values():
                value["changed_token_scores"] = value.pop("accepted")
            tasks["hellaswag" if key == "data" else key] = dict(**result, sha256=digest(data))
            print(label, key, {k: v["correct"] for k, v in result["results"].items()}, flush=True)
        report["samples"][label] = tasks
    atomic_json(path, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt-only", action="store_true")
    for key in ("base", "data", "output", "exclude"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
