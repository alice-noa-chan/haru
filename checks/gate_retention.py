"""Check paired story facts for each gate without recomputing frozen blocks."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from checks.gate_scaling import MODELS
from checks.haru_family import Codec
from checks.story_quality import evaluate
from haru.architecture.gate_update import load_gate_update
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json


class SharedPrefix:
    """Cache only the exact input batches of one frozen decoder during this check."""

    def __init__(self, model):
        self.model = model
        self.cfg = model.cfg
        self.batches = {}

    def parameters(self):
        return self.model.parameters()

    @torch.inference_mode()
    def __call__(self, ids, *, positions):
        key = (tuple(ids.shape), ids.numpy().tobytes())
        if key not in self.batches:
            hidden, rope = self.model.embed(ids)
            for block in self.model.blocks[:-1]:
                hidden = block(hidden, rope)
            self.batches[key] = (hidden, rope)
        hidden, rope = self.batches[key]
        output = self.model.blocks[-1](hidden, rope)
        return F.linear(self.model.norm(output[positions]), self.model.embedding.weight)


def check(name, roots, reports):
    codec = Codec(name)
    base, _, binding = load_base(load_profile(name), Path("runs") / (name + "-main") / "best.pt", codec.path)
    cached = SharedPrefix(base.eval())
    results = dict(base=evaluate(cached, codec.tok, 8)["all"], updates=[])
    for root, report in zip(roots, reports, strict=True):
        row = dict(seed=report["seed"])
        for kind in ("head", "channel"):
            path = root / f"{name}-{kind}.pt"
            if digest(path) != report["models"][name][kind + "_scores"]["sha256"]:
                raise ValueError("Mismatched gate checkpoint")
            base.blocks[-1].gate_update = None
            load_gate_update(base, binding, path)
            row[kind] = evaluate(cached, codec.tok, 8)["all"]
        results["updates"].append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    torch.set_num_threads(2)
    reports = [json.loads((root / "metrics.json").read_bytes()) for root in args.roots]
    if len({r["seed"] for r in reports}) != len(reports):
        parser.error("Duplicate experiment seed")
    facts = {}
    for name in MODELS:
        facts[name] = check(name, args.roots, reports)
        print(name, facts[name], flush=True)
    atomic_json(args.output, dict(facts=facts, trials=reports))


if __name__ == "__main__":
    main()
