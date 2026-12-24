"""Compare the same frozen two-pass decisions on public validation questions."""

from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.peer import project, shared_prefix
from haru.gate_transfer import TASKS, answer_positions, evaluate_batches, questions
from haru.peer_fit import parser
from haru.peer_measure import evaluate_batch, load_models
from haru.reasoning_io import digest
from haru.runtime import atomic_json


def score_batch(model, once, rows):
    tokens, r, pos = answer_positions(rows)
    outputs = evaluate_batch(model, once, tokens[:, :-1], (r, pos), tokens[r, pos + 1], depths=(1, 2))
    scores = {}
    for name, out in outputs.items():
        totals = torch.zeros(len(rows)).scatter_add_(0, r, -out.loss)
        scores[name] = totals, int((out.action != 0).sum())
    return scores, len(r)


@torch.inference_mode()
def fixed_pair(model, rows):
    """Recheck only the selected two-pass blend against its own dense draft."""
    tokens, r, pos = answer_positions(rows)
    base = model.base
    anchor, rope = shared_prefix(base, tokens[:, :-1])
    draft = project(base, base.norm, base.blocks[-1](anchor, rope), (r, pos))
    advice = model.peer.predict(base, anchor, rope, 2, (r, pos))

    def totals(logits):
        losses = F.cross_entropy(logits, tokens[r, pos + 1], reduction="none")
        return torch.zeros(len(rows)).scatter_add_(0, r, -losses)

    return {"dense": (totals(draft), 0), "mix_2": (totals(torch.lerp(draft, advice, 0.25)), len(r))}, len(r)


def run(args):
    path = args.output / ("replication.json" if args.replicate else "public.json")
    if path.exists():
        raise FileExistsError(path)
    model, once, _, report = load_models(args)
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    report["tasks"] = {}
    for task in TASKS:
        file = args.exclude / f"{task}-validation.parquet"
        if args.replicate:
            samples = list(questions(task, file, 160))
            result = evaluate_batches(tok, samples, lambda rows: fixed_pair(model, rows))
        else:
            samples = list(questions(task, file, 128, confirm=True))
            result = evaluate_batches(tok, samples, lambda rows: score_batch(model, once, rows))
        name = "hellaswag" if task == "data" else task
        report["tasks"][name] = dict(**result, sha256=digest(file))
        print(name, {k: r["correct"] for k, r in result["results"].items()}, flush=True)
    atomic_json(path, report)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--replicate", action="store_true", help="Check only the fixed blend on 640 disjoint questions")
    p.add_argument("--exclude", type=Path, required=True)
    run(p.parse_args())
