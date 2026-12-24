"""Compare fixed and learned two-pass hybrid paths on matched public questions."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.depth import DepthPolicy
from haru.gate_transfer import TASKS, evaluate_batches, questions
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_review
from haru.runtime import atomic_json


@torch.inference_mode()
def batch_scores(model, policy, rows):
    tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor(x[0]) for x in rows], batch_first=True)
    offsets = [range(start - 1, len(ids) - 1) for ids, start, *_ in rows]
    r = torch.tensor([i for i, span in enumerate(offsets) for _ in span])
    pos = torch.tensor([t for span in offsets for t in span])
    anchor, draft, rope = model.draft_state(tokens[:, :-1])

    def score(state):
        logits = model.base.readout(state, rope, (r, pos))
        values = -F.cross_entropy(logits, tokens[r, pos + 1], reduction="none")
        return torch.zeros(len(rows)).scatter_add_(0, r, values)

    results = {"dense": (score(draft), 0)}
    for step, (state, _, _, _) in enumerate(model.refinements(anchor, draft, rope, 2), 1):
        results["fixed_" + str(step)] = (score(state), len(pos))
    limits = policy.limits(draft, cap="medium")
    state = draft
    for state, _, _, _ in model.refinements(anchor, draft, rope, 2, limits=limits):
        pass
    results["routed"] = (score(state), int((limits[r, pos] > 0).sum()))
    return results, len(r)


def load(args):
    base, identity, binding = load_base(load_profile("sora"), args.base, args.tokenizer)
    model = load_review(base, binding, args.review).eval()
    checkpoint = torch.load(args.policy, weights_only=True, map_location="cpu")
    if checkpoint["binding"] != binding or checkpoint["review_sha256"] != digest(args.review):
        raise ValueError("The depth policy belongs to a different reviewer")
    policy = DepthPolicy(base.cfg.width)
    policy.load_state_dict(checkpoint["policy"])
    return (
        model,
        policy.eval(),
        dict(
            base_seed=identity["seed"],
            binding=binding,
            policy_sha256=digest(args.policy),
            review_sha256=checkpoint["review_sha256"],
        ),
    )


def run(args):
    if args.output.exists():
        raise ValueError("Use a new report path")
    model, policy, info = load(args)
    tok = Tokenizer.from_file(str(args.tokenizer))
    report = dict(**info, selection_seed=1753, tasks={})
    for task in TASKS:
        path = args.exclude / (task + "-validation.parquet")
        samples = list(questions(task, path, 160))
        data = evaluate_batches(tok, samples, lambda rows: batch_scores(model, policy, rows))
        report["tasks"]["hellaswag" if task == "data" else task] = dict(**data, sha256=digest(path))
        print(task, data["results"], flush=True)
    atomic_json(args.output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "review", "tokenizer", "policy", "exclude", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
