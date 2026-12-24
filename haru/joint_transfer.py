"""Score the continued models and their unedited drafts on the same public questions."""

from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.gate_transfer import TASKS, answer_positions, evaluate_batches, questions
from haru.joint_eval import load_trial, parser, predictions
from haru.reasoning_io import digest
from haru.runtime import atomic_json


@torch.inference_mode()
def batch_scores(models, rows):
    tokens, r, pos = answer_positions(rows)
    target = tokens[r, pos + 1]
    scores = {}
    for name, logits in predictions(models, tokens[:, :-1], (r, pos)):
        losses = F.cross_entropy(logits, target, reduction="none")
        totals = torch.zeros(len(rows)).scatter_add_(0, r, -losses)
        scores[name] = (totals, len(r) if name in ("middle", "last") else 0)
    return scores, len(r)


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    models, _, report = load_trial(args)
    if "pilot" not in models:
        raise ValueError("Use a continuation run for the public comparison")
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    report.update(selection_seed=1753, tasks={})
    for key in TASKS:
        path = args.exclude / (key + "-validation.parquet")
        samples = list(questions(key, path, 160))
        result = evaluate_batches(
            tok,
            samples,
            lambda rows: batch_scores(models, rows),
            references={"middle": "middle_off", "last": "last_off", "dense": "pilot"},
        )
        report["tasks"]["hellaswag" if key == "data" else key] = dict(**result, sha256=digest(path))
        print(args.run, key, {name: m["correct"] for name, m in result["results"].items()}, flush=True)
    atomic_json(args.output, report)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--exclude", type=Path, required=True)
    run(p.parse_args())
