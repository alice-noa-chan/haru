"""Compare candidate coverage from intermediate blocks with equally large dense lists."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.candidates import COUNT, read_layers
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


def compare(dense, extra, gold, seen, count=COUNT):
    """Compare each union to a dense list with exactly as many distinct guesses."""
    union = torch.cat((dense[:, :count], extra), 1).sort(1).values
    size = 1 + (union[:, 1:] != union[:, :-1]).sum(1)
    if (size > dense.shape[1]).any():
        raise ValueError("Need enough dense candidates to match every union")
    matches = dense == gold[:, None]
    original = matches[:, :count].any(1)
    combined = (union == gold[:, None]).any(1)
    ranks = torch.arange(dense.shape[1], device=dense.device)
    matched = (matches & (ranks < size[:, None])).any(1)
    extra_hit = combined & ~original
    dense_hit = matched & ~original
    return Counter(
        candidates=int(size.sum()),
        added=int(extra_hit.sum()),
        dense_added=int(dense_hit.sum()),
        union_only=int((combined & ~matched).sum()),
        dense_only=int((matched & ~combined).sum()),
        absent_added=int((extra_hit & ~seen).sum()),
        absent_dense_added=int((dense_hit & ~seen).sum()),
    )


@torch.inference_mode()
def measure(base, windows):
    totals = Counter()
    results = {name: Counter() for name in ("4", "7", "10", "all")}
    for batch in windows.split(2):
        ids = batch[:, :-1]
        _, logits, traces = read_layers(base, ids)
        dense = logits.flatten(0, 1).topk(4 * COUNT).indices
        candidates = {}
        for name, trace in zip(("4", "7", "10"), traces, strict=True):
            scores = F.linear(base.norm(trace), base.embedding.weight).flatten(0, 1)
            candidates[name] = scores.topk(COUNT).indices
        candidates["all"] = torch.cat(list(candidates.values()), 1)
        gold = batch[:, 1:].reshape(-1)
        visible = torch.ones(ids.size(1), ids.size(1), dtype=torch.bool).tril()
        seen = ((batch[:, 1:, None] == ids[:, None, :]) & visible).any(-1).flatten()
        hits = (dense[:, :COUNT] == gold[:, None]).any(1)
        totals.update(
            targets=len(gold),
            inside=int(hits.sum()),
            absent=int((~seen).sum()),
            absent_inside=int((hits & ~seen).sum()),
        )
        for name, extra in candidates.items():
            results[name].update(compare(dense, extra, gold, seen))
    return dict(**totals, results=results)


def sample_rows(size):
    sample = np.random.default_rng(671).permutation(size)[7168:7296]
    if len(sample) != 128:
        raise ValueError("Need another 128 validation rows")
    return sample


def run(args):
    output = args.output / "coverage.json"
    if output.exists():
        raise FileExistsError(output)
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    valid = read_rows(args.data, load_sample(profile, args.data, identity), "valid")
    sample = sample_rows(len(valid))
    if valid.shape[1] < 129:
        raise ValueError("Need 128 targets per row")
    report = measure(base.eval(), torch.tensor(valid[sample, :129], dtype=torch.long))
    report.update(binding=binding, validation=checksum(sample), seed=identity["seed"])
    atomic_json(output, report)
    print(report["seed"], report["inside"], report["results"]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
