"""Score matched candidate lists on two disjoint public validation samples."""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.architecture.candidates import CandidateHead, extract
from haru.gate_transfer import TASKS, answer_positions, evaluate_batches, questions
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json
from haru.width_data import parser
from haru.width_trial import SOURCES, WIDTHS, edits


def load_heads(root, binding):
    report = json.loads((root / "trial.json").read_bytes())
    path = root / "heads.pt"
    if report["binding"] != binding or digest(path) != report["weights"]:
        raise ValueError("Wrong width trial or modified reviewer file")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["binding"] != binding or state["training"] != report["splits"]["fit"]:
        raise ValueError("Reviewer and training records differ")
    heads = {}
    for count in WIDTHS:
        for source in SOURCES:
            key = f"{source}_{count}"
            head = CandidateHead(source)
            head.load_state_dict(state["heads"][key])
            heads[key] = head.eval()
    return heads


@torch.inference_mode()
def score_batch(base, heads, rows, *, proposals=edits):
    tokens, r, pos = answer_positions(rows)
    logits, ids, values, fields = extract(base, tokens[:, :-1], (r, pos), count=32)
    target = tokens[r, pos + 1, None]
    dense = logits.log_softmax(-1).gather(1, target).flatten()
    match = ids == target

    def total(scores):
        return torch.zeros(len(rows)).scatter_add_(0, r, scores)

    result = {"dense": (total(dense), 0)}
    for name, change in proposals(heads, values, fields):
        gain = (change * match[:, : change.size(1)]).sum(1)
        result[name] = total(dense + gain), int((gain != 0).sum())
    return result, len(r)


def score_questions(args, tok, scorer, references):
    tasks = {}
    for task in TASKS:
        source = args.exclude / f"{task}-validation.parquet"
        sample = list(questions(task, source, 160 if args.replicate else 128, confirm=not args.replicate))
        stats = evaluate_batches(tok, sample, scorer, references=references)
        name = "hellaswag" if task == "data" else task
        for row in stats["results"].values():
            row["changed_token_scores"] = row.pop("accepted")
        tasks[name] = dict(**stats, sha256=digest(source))
        print(name, {k: v["correct"] for k, v in stats["results"].items()}, flush=True)
    return tasks


def run(args):
    path = args.output / ("replication.json" if args.replicate else "public.json")
    if path.exists():
        raise FileExistsError(path)
    tokfile = args.data / "tokenizer.json"
    base, _, binding = load_base(load_profile("sora"), args.base, tokfile)
    base.eval()
    heads = load_heads(args.output, binding)
    tok = Tokenizer.from_file(str(tokfile))
    tasks = score_questions(
        args,
        tok,
        lambda rows: score_batch(base, heads, rows),
        {"combined_32": "combined_16", "restricted_32": "combined_32", "split_32": "combined_32"},
    )
    atomic_json(path, dict(binding=binding, trial=digest(args.output / "trial.json"), tasks=tasks))


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--exclude", type=Path, required=True)
    p.add_argument("--replicate", action="store_true")
    run(p.parse_args())
