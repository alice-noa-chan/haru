"""Compare repetition in greedy continuations from identical English prefixes."""

import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from haru.architecture.recurrence import ContextDecoder
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_head, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


def repeats(tokens):
    spans = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    return len(spans) - len(set(spans)), len(spans)


@torch.inference_mode()
def continuations(model, ids, effort, pad, eos, steps, *, prompt_only=False):
    start = ids.size(1)
    for step in range(steps):
        options = {"generated": step} if prompt_only else {}
        if effort is not None:
            options["effort"] = effort
        logits = model(ids, positions=(slice(None), -1), **options)
        logits[:, pad] = -torch.inf
        ids = torch.cat((ids, logits.argmax(-1, keepdim=True)), 1)
    rows = ids[:, start:].tolist()
    return [x[: x.index(eos)] if eos in x else x for x in rows]


def summarize(rows, reference):
    counts = [repeats(row) for row in rows]
    deltas = [n - repeats(old)[0] for (n, _), old in zip(counts, reference, strict=True)]
    return dict(
        changed=sum(x != y for x, y in zip(rows, reference, strict=True)),
        tokens=sum(map(len, rows)),
        repeated=sum(n for n, _ in counts),
        total=sum(n for _, n in counts),
        more=sum(x > 0 for x in deltas),
        less=sum(x < 0 for x in deltas),
        per_prompt=counts,
    )


def run(args):
    path = args.output / ("prompt-generation.json" if args.prompt_only else "generation.json")
    if path.exists():
        raise FileExistsError(path)
    profile = load_profile("sora")
    tokfile = args.data / "tokenizer.json"
    tok = Tokenizer.from_file(str(tokfile))
    base, identity, binding = load_base(profile, args.base, tokfile)
    head = args.output / "both.pt"
    model = ContextDecoder(base, load_head(head, binding)).eval()
    valid = read_rows(args.data, load_sample(profile, args.data, identity), "valid")
    order = np.random.default_rng(671).permutation(len(valid))[4608:]
    pad, eos = tok.token_to_id("<pad>"), tok.token_to_id("<eos>")
    candidates = valid[order, :48]
    inputs = torch.tensor(candidates[~np.isin(candidates, [pad, eos]).any(1)][:32], dtype=torch.long)
    if inputs.shape != (32, 48):
        raise ValueError("Need 32 uninterrupted English prompts")
    result = {}
    for effort in ("none", "xhigh"):
        rows = continuations(model, inputs, effort, pad, eos, 32, prompt_only=args.prompt_only)
        if effort == "none":
            reference = rows
        result[effort] = summarize(rows, reference)
        print(effort, {k: v for k, v in result[effort].items() if k != "per_prompt"}, flush=True)
    atomic_json(path, dict(binding=binding, head=digest(head), prompt_only=args.prompt_only, results=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt-only", action="store_true")
    for key in ("base", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
