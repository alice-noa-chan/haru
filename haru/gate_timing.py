"""Time live decisions on equal-length prefixes with no cached hidden states."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.depth import DepthPolicy, routed_logits
from haru.architecture.intervention import PRIOR, STATS, STRENGTHS, before_review
from haru.architecture.recall import dense_features
from haru.gate_cache import context_states
from haru.gate_transfer import load_models
from haru.gate_trial import choose, scores
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_review, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


def decide(base, reader, ids, policy):
    gate, cutoff, extra = policy
    if extra:
        hidden, context = context_states(base, ids)
    else:
        hidden = dense_features(base, ids)
    state = hidden[:, -1]
    last = torch.full((len(ids),), ids.size(1) - 1, device=ids.device)
    draft = F.linear(state, base.embedding.weight)
    if gate.inputs == "prior":
        # This policy can physically skip the reader for rejected rows.
        prior = before_review(state, ids, last, draft)[0]
        blanks = prior.new_zeros((len(ids), STATS - PRIOR))
        features = torch.cat((prior, blanks, state), 1)
        accepted = choose(scores(gate(features)), cutoff) > 0
        output = draft.clone()
        if accepted.any():
            windows, visible = source_windows(reader, ids[accepted])
            output[accepted] = reader.reader(windows, visible, ids[accepted], draft[accepted])
        return output
    features, proposal = reader(state, ids, last, draft)
    if extra:
        features = torch.cat((features, context[:, -1]), 1)
    index = choose(scores(gate(features)), cutoff)
    weight = draft.new_tensor(STRENGTHS)[index]
    return torch.lerp(draft, proposal, weight[:, None])


def source_windows(reader, ids):
    from haru.architecture.association import evidence

    last = torch.full((len(ids),), ids.size(1) - 1, device=ids.device)
    return evidence(reader.table, ids, last, right=6)


@torch.inference_mode()
def measure(paths, rows):
    times = {k: [] for k in paths}
    names = list(paths)
    for name in names:
        paths[name](rows[:1])
    for i, ids in enumerate(rows.split(1)):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            start = perf_counter()
            result = paths[name](ids)
            seconds = perf_counter() - start
            if not torch.isfinite(result).all():
                raise ValueError("Non-finite output")
            times[name].append(1000 * seconds)
    ref = times["dense"]
    return {
        k: dict(median_ms=median(values), paired_ratio=median([a / b for a, b in zip(values, ref, strict=True)]))
        for k, values in times.items()
    }


def run(args):
    if args.output.exists():
        raise ValueError("Choose a fresh timing report")
    base, reader, gates, info = load_models(args)
    model = load_review(base, info["binding"], args.review).eval()
    weights = torch.load(args.policy, map_location="cpu", weights_only=True)
    if weights["binding"] != info["binding"] or weights["review_sha256"] != digest(args.review):
        raise ValueError("Wrong depth policy")
    policy = DepthPolicy(base.cfg.width)
    policy.load_state_dict(weights["policy"])
    identity = torch.load(args.base, map_location="cpu", weights_only=True)["identity"]
    meta = load_sample(load_profile("sora"), args.tokenizer.parent, identity)
    valid = read_rows(args.tokenizer.parent, meta, "valid")
    rows = torch.tensor(valid[:27, :96].astype(np.int64))
    last = (slice(None), -1)
    paths = {"dense": lambda x: base(x, positions=last)}
    for arm in ("prior", "risk", "strength", "combined"):
        paths[arm] = lambda x, k=arm: decide(base, reader, x, gates[k + "_233"])
    for level in ("medium", "xhigh"):
        paths[level] = lambda x, k=level: model(x, positions=last, effort=k)
        paths[level + "_routed"] = lambda x, k=level: routed_logits(model, x, policy, cap=k, positions=last)[0]
    results = measure(paths, rows)
    print(results, flush=True)
    atomic_json(
        args.output,
        dict(
            **info,
            review_sha256=digest(args.review),
            policy_sha256=digest(args.policy),
            threads=torch.get_num_threads(),
            length=96,
            windows=len(rows),
            timings=results,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "reader", "review", "policy", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    run(parser.parse_args())
