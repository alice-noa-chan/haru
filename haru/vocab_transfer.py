"""Apply the vocabulary readers and quarter-copy policies to the same evaluation subset."""

from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.intervention import Decision, Proposal
from haru.gate_transfer import TASKS, answer_positions, evaluate_batches, parser, questions
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json
from haru.vocab_trial import VocabReview, propose, states, weak_copy


def load_readers(args, binding, seed, width):
    state = torch.load(args.reader, weights_only=True, map_location="cpu")
    if state["binding"] != binding:
        raise ValueError("Use the original reader")
    copy = Proposal(state)
    heads = {"copy": copy}
    hashes = {"copy": digest(args.reader)}
    policies = {}
    for init in (233, 997):
        policies["copy", init] = weak_copy(args.root, seed, binding, hashes["copy"], init)
        hashes["weak_" + str(init)] = digest(args.root / f"confirm-{seed}" / f"weak-{init}.pt")
    for name in ("middle", "last"):
        path = args.root / f"vocab-{seed}" / (name + ".pt")
        weights = torch.load(path, weights_only=True, map_location="cpu")
        if weights["binding"] != binding:
            raise ValueError("Wrong vocabulary reader")
        head = VocabReview(width)
        head.load_state_dict(weights["reader"])
        heads[name] = head.eval()
        hashes[name] = digest(path)
        for action, values in weights["gates"].items():
            gate = Decision(width)
            gate.load_state_dict(values["gate"])
            policies[name, action] = (gate.eval(), values["cutoff"])
    return heads, policies, hashes


@torch.inference_mode()
def batch_scores(base, heads, policies, rows):
    tokens, r, pos = answer_positions(rows)
    ids = tokens[:, :-1]
    last, middle = states(base, ids)
    total = {}
    for idx in torch.arange(len(r)).split(64):
        ri, p = r[idx], pos[idx]
        state = last[ri, p]
        draft = F.linear(state, base.embedding.weight)
        target = tokens[ri, p + 1]

        def likelihood(logits):
            return -F.cross_entropy(logits, target, reduction="none")

        def record(key, values, count):
            if key not in total:
                total[key] = [torch.zeros(len(rows)), 0]
            total[key][0].scatter_add_(0, ri, values)
            total[key][1] += count

        dense = likelihood(draft)
        record("dense", dense, 0)
        for name, head in heads.items():
            if name == "copy":
                features, edit = head(state, ids[ri], p, draft)
            else:
                src = middle[ri, p] if name == "middle" else state
                features, edit = propose(head, state, src, base.embedding.weight, ids[ri], p, draft)
            quarter = likelihood(torch.lerp(draft, edit, 0.25))
            full = likelihood(edit)
            record(name + "_quarter", quarter, len(ri))
            record(name + "_full", full, len(ri))
            for k in (233, 997) if name == "copy" else (1, 3):
                gate, cutoff = policies[name, k]
                accept = gate(features).flatten().sigmoid() > cutoff
                reviewed = full if k == 3 else quarter
                record(f"{name}_gated_{k}", torch.where(accept, reviewed, dense), int(accept.sum()))
    return total, len(pos)


def run(args):
    if args.output.exists():
        raise ValueError("Use a new output file")
    base, identity, binding = load_base(load_profile("sora"), args.base, args.tokenizer)
    heads, policies, hashes = load_readers(args, binding, identity["seed"], base.cfg.width)
    tok = Tokenizer.from_file(str(args.tokenizer))
    report = dict(
        binding=binding,
        base_seed=identity["seed"],
        artifacts=hashes,
        selection_seed=4141 if args.confirm else 1753,
        tasks={},
    )
    for key in TASKS:
        path = args.exclude / (key + "-validation.parquet")
        samples = list(questions(key, path, 128 if args.confirm else 160, confirm=args.confirm))
        result = evaluate_batches(tok, samples, lambda rows: batch_scores(base, heads, policies, rows))
        report["tasks"]["hellaswag" if key == "data" else key] = dict(**result, sha256=digest(path))
        print(key, {k: v["correct"] for k, v in result["results"].items()}, flush=True)
    atomic_json(args.output, report)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--exclude", type=Path, required=True)
    p.add_argument("--confirm", action="store_true", help="Exclude the first 160 rows per task and draw 128 more")
    run(p.parse_args())
