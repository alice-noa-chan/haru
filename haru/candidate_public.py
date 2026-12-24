"""Compare fixed candidate reviewers on the existing validation question sample."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.architecture.candidates import SOURCES, CandidateHead, correction, extract, grouped_correction
from haru.gate_transfer import TASKS, answer_positions, evaluate_batches, questions
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json


def load_heads(root, binding):
    report = json.loads((root / "english.json").read_bytes())
    if report["binding"] != binding:
        raise ValueError("Wrong candidate training run")
    heads = {}
    for name in SOURCES:
        path = root / f"{name}.pt"
        if digest(path) != report["heads"][name]["sha256"]:
            raise ValueError("Candidate weights differ from the experiment record")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["binding"] != binding or state["source"] != name:
            raise ValueError("Use the matching candidate source, checkpoint and tokenizer")
        head = CandidateHead(name)
        head.load_state_dict(state["head"])
        heads[name] = head.eval()
    return heads


@torch.inference_mode()
def score_batch(base, heads, rows, *, include_groups=False):
    tokens, r, pos = answer_positions(rows)
    logits, ids, values, fields = extract(base, tokens[:, :-1], (r, pos))
    # Only the scorer sees the next token, including answers outside the shortlist.
    target = tokens[r, pos + 1, None]
    dense = logits.log_softmax(-1).gather(1, target).flatten()
    match = ids == target

    def total(scores):
        return torch.zeros(len(rows)).scatter_add_(0, r, scores)

    out = {"dense": (total(dense), 0)}
    for name, head in heads.items():
        delta, risk = head(fields)
        changes = {name: correction(values, delta)}
        if include_groups and name == "combined":
            changes["grouped"] = grouped_correction(values, delta, fields)
        for key, change in changes.items():
            gain = (match * change).sum(1)
            out[key] = (total(dense + gain), len(r))
            out[key + "_guard"] = (total(dense + gain * (risk > 0)), int((risk > 0).sum()))
    return out, len(r)


def run(args):
    output = args.output / ("replication.json" if args.replicate else "public.json")
    if output.exists():
        raise FileExistsError(output)
    tokfile = args.data / "tokenizer.json"
    base, _, binding = load_base(load_profile("sora"), args.base, tokfile)
    base.eval()
    tok = Tokenizer.from_file(str(tokfile))
    heads = load_heads(args.output, binding)
    if args.replicate:
        heads = {k: heads[k] for k in ("split", "combined")}
    report = dict(binding=binding, training=digest(args.output / "english.json"), tasks={})
    for task in TASKS:
        path = args.exclude / f"{task}-validation.parquet"
        sample = list(questions(task, path, 160 if args.replicate else 128, confirm=not args.replicate))
        result = evaluate_batches(
            tok, sample, lambda rows: score_batch(base, heads, rows, include_groups=args.replicate)
        )
        name = "hellaswag" if task == "data" else task
        report["tasks"][name] = dict(**result, sha256=digest(path))
        print(name, {k: v["correct"] for k, v in result["results"].items()}, flush=True)
    atomic_json(output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replicate", action="store_true", help="Use the other 640 questions and include grouped edits")
    for name in ("base", "data", "output", "exclude"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
