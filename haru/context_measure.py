"""Check whether the context head improves English validation loss and top predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from haru.architecture.recurrence import LOOKBACK, SOURCES, observe
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_head, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


def load_heads(root, binding):
    report = json.loads((root / "fit.json").read_bytes())
    if report["binding"] != binding:
        raise ValueError("Wrong context training report")
    heads = {}
    for name in SOURCES:
        path = root / f"{name}.pt"
        if digest(path) != report["heads"][name]:
            raise ValueError("Review weights differ from the training report")
        heads[name] = load_head(path, binding)
        if heads[name].source != name:
            raise ValueError("Wrong review source")
    return heads, report


def summarize(loss, choice, baseline, original, gold, available):
    correct = choice == gold
    before = original == gold
    delta = loss - baseline
    window = delta.mean(1)
    report = dict(
        nll=loss.mean().item(),
        delta=delta.mean().item(),
        paired_se=(window.std() / len(window) ** 0.5).item(),
        improved_windows=int((window < 0).sum()),
        correct=int(correct.sum()),
        changed=int((original != choice).sum()),
        fixes=int((correct & ~before).sum()),
        lost=int((~correct & before).sum()),
    )
    for key, mask in (("available", available), ("absent", ~available)):
        report[key] = dict(
            count=int(mask.sum()),
            delta=delta[mask].mean().item() if mask.any() else None,
            fixes=int((mask & correct & ~before).sum()),
            lost=int((mask & ~correct & before).sum()),
        )
    return report


def recent(seen, limit):
    if limit is None:
        return seen
    # Visible candidates form a contiguous prefix, ending with the current token.
    start = seen.visible.sum(1, keepdim=True) - limit
    positions = torch.arange(seen.tokens.size(1), device=seen.tokens.device)
    return seen._replace(visible=seen.visible & (positions >= start))


@torch.inference_mode()
def measure(base, heads, windows, *, sweep=False, prompt=None):
    losses, choices, available = {}, {}, []
    if prompt is not None and (not 1 <= prompt < windows.size(1) or sweep):
        raise ValueError("Choose a fixed nonempty prompt followed by at least one token")
    start = prompt or 1
    for chunk in windows.split(2):
        seen, _ = observe(base, chunk[:, :-1], (slice(None), slice(start - 1, None)))
        gold = chunk[:, start:].reshape(-1, 1)
        available.append(((seen.tokens == gold) & seen.visible).any(1))
        for name, head in {"dense": None, **heads}.items():
            inputs = recent(seen, LOOKBACK[name]) if sweep and head is not None else seen
            if prompt is not None and name == "prompt":
                inputs = seen.before(prompt)
            scores = seen.draft if head is None else head(inputs).clamp_min(1e-30).log()
            losses.setdefault(name, []).append(-scores.gather(1, gold).flatten())
            choices.setdefault(name, []).append(scores.argmax(1))
    gold = windows[:, start:]
    mask = torch.cat(available).view_as(gold)
    losses = {k: torch.cat(v).view_as(gold).double() for k, v in losses.items()}
    choices = {k: torch.cat(v).view_as(gold) for k, v in choices.items()}
    return {k: summarize(v, choices[k], losses["dense"], choices["dense"], gold, mask) for k, v in losses.items()}


def run(args):
    output = args.output / ("effort.json" if args.sweep else "english.json")
    if args.continuation:
        output = args.output / "continuation.json"
    if output.exists():
        raise FileExistsError(output)
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    heads, fit = load_heads(args.output, binding)
    valid = read_rows(args.data, load_sample(profile, args.data, identity), "valid")
    indices = np.random.default_rng(671).permutation(len(valid))[4096:4608]
    if len(indices) != 512 or valid.shape[1] < 257:
        raise ValueError("Need both complete validation sets")
    report = dict(fit=fit, results={})
    if args.continuation:
        rows = np.random.default_rng(671).permutation(len(valid))[5500:5756]
        if len(rows) != 256:
            raise ValueError("Need 256 continuation windows")
        samples = torch.tensor(valid[rows, :256], dtype=torch.long)
        variants = {"full": heads["both"], "prompt": heads["both"]}
        report["results"] = measure(base.eval(), variants, samples, prompt=128)
        atomic_json(output, report)
        return
    if args.sweep:
        heads = {name: heads["both"] for name in LOOKBACK if name != "none"}
        rows = np.random.default_rng(671).permutation(len(valid))[5120:5248]
        if len(rows) != 128:
            raise ValueError("Need 128 additional validation windows")
        samples = torch.tensor(valid[rows, :257], dtype=torch.long)
        report["results"] = measure(base.eval(), heads, samples, sweep=True)
        atomic_json(output, report)
        return
    for width, rows in zip((128, 256), np.split(indices, 2), strict=True):
        samples = torch.tensor(valid[rows, : width + 1], dtype=torch.long)
        result = measure(base.eval(), heads, samples)
        report["results"][width] = result
        print(width, {k: (round(v["delta"], 5), v["fixes"], v["lost"]) for k, v in result.items()}, flush=True)
    atomic_json(output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--sweep", action="store_true")
    modes.add_argument("--continuation", action="store_true")
    for key in ("base", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
