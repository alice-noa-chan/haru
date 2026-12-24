"""Check whether separate probability budgets protect first occurrences."""

import argparse
from pathlib import Path

import numpy as np
import torch

from haru.architecture.candidates import correction, grouped_correction
from haru.candidate_public import load_heads
from haru.candidate_trial import collect
from haru.context_measure import summarize
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


@torch.inference_mode()
def compare(head, data, width):
    delta, risk = head(data.fields)
    expected = data.target.view(-1, width)
    original = torch.zeros_like(expected)
    baseline = data.old_loss.view_as(expected).double()
    seen = data.seen.view_as(expected)
    results = {}
    for name, edits in (
        ("shared", correction(data.values, delta)),
        ("grouped", grouped_correction(data.values, delta, data.fields)),
    ):
        for guard in (False, True):
            change = edits.masked_fill(risk[:, None] <= 0, 0) if guard else edits
            choice = (data.values + change).argmax(-1).view_as(expected)
            gain = change.gather(1, data.target.clamp_min(0)[:, None]).view_as(expected)
            loss = baseline - gain.masked_fill(expected < 0, 0).double()
            results[name + ("_guard" if guard else "")] = summarize(loss, choice, baseline, original, expected, seen)
    return dict(
        correct=int((expected == 0).sum()), nll=baseline.mean().item(), targets=expected.numel(), results=results
    )


def run(args):
    output = args.output / "groups.json"
    if output.exists():
        raise FileExistsError(output)
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    head = load_heads(args.output, binding)["combined"]
    valid = read_rows(args.data, load_sample(profile, args.data, identity), "valid")
    sample = np.random.default_rng(671).permutation(len(valid))[6656:6784]
    if len(sample) != 128 or valid.shape[1] < 129:
        raise ValueError("Need 128 new rows with at least 129 tokens each")
    data = collect(base.eval(), torch.tensor(valid[sample, :129], dtype=torch.long))
    report = compare(head, data, 128)
    report.update(binding=binding, training=digest(args.output / "english.json"), validation=checksum(sample))
    atomic_json(output, report)
    for name, row in report["results"].items():
        print(name, row["delta"], row["correct"] - report["correct"], row["absent"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
