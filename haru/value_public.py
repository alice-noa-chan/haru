"""Check frozen edit decisions on the two existing public question samples."""

import json

import torch
from tokenizers import Tokenizer

from haru.architecture.candidates import extract
from haru.architecture.value import ValueDecoder, ValueReview
from haru.gate_transfer import TASKS, answer_positions, evaluate_batches, questions
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.value_data import inputs, parser
from haru.value_trial import policies


def load_rules(root, head, info):
    report = json.loads((root / "trial.json").read_bytes())
    path = root / "rules.pt"
    if report["info"] != info or report["rules"] != digest(path):
        raise ValueError("Wrong value trial or changed rules")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["info"] != info or state["scale"] != report["scale"]:
        raise ValueError("Rules do not match the recorded trial")
    review = ValueReview(head)
    review.rules.load_state_dict(state["rules"])
    return review.eval(), state["scale"]


def load_model(args):
    base, head, _, info = inputs(args)
    review, scale = load_rules(args.output, head, info)
    return ValueDecoder(base, review).eval(), scale, info


@torch.inference_mode()
def score_batch(model, scale, rows):
    tokens, r, pos = answer_positions(rows)
    logits, ids, values, fields = extract(model.base, tokens[:, :-1], (r, pos))
    target = tokens[r, pos + 1, None]
    dense = logits.log_softmax(-1).gather(1, target).flatten()
    match = ids == target

    def total(scores):
        return torch.zeros(len(rows)).scatter_add_(0, r, scores)

    result = {"dense": (total(dense), 0)}
    for name, change, _ in policies(model.review, values, fields, scale):
        gain = (match * change).sum(1)
        result[name] = total(dense + gain), int((change != 0).any(1).sum())
    return result, len(r)


def run(args):
    output = args.output / ("replication.json" if args.replicate else "public.json")
    if output.exists():
        raise FileExistsError(output)
    model, scale, info = load_model(args)
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    report = dict(info=info, trial=digest(args.output / "trial.json"), tasks={})
    for task in TASKS:
        path = args.exclude / f"{task}-validation.parquet"
        sample = list(questions(task, path, 160 if args.replicate else 128, confirm=not args.replicate))
        result = evaluate_batches(
            tok,
            sample,
            lambda rows: score_batch(model, scale, rows),
            references={"low": "always", "medium": "always", "high": "always", "xhigh": "always"},
        )
        name = "hellaswag" if task == "data" else task
        report["tasks"][name] = dict(**result, sha256=digest(path))
        print(info["seed"], name, {k: v["correct"] for k, v in result["results"].items()}, flush=True)
    atomic_json(output, report)


if __name__ == "__main__":
    from pathlib import Path

    p = parser(__doc__)
    p.add_argument("--exclude", type=Path, required=True)
    p.add_argument("--replicate", action="store_true")
    run(p.parse_args())
