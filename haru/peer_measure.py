"""Separate the value of the peer, repeated passes and gate on real next words."""

from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.peer import project, shared_prefix
from haru.architecture.peer_gate import choices, statistics
from haru.context_measure import summarize
from haru.peer_fit import parser
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_peer, load_peer_decoder, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


class Outcome(NamedTuple):
    loss: torch.Tensor
    top: torch.Tensor
    action: torch.Tensor


def score(logits, target, action):
    return Outcome(
        F.cross_entropy(logits, target, reduction="none"), logits.argmax(-1), torch.full_like(target, action)
    )


def pick(amount, dense, toward, away):
    return Outcome(
        *(
            torch.where(amount > 0, a, torch.where(amount < 0, b, d))
            for d, a, b in zip(dense, toward, away, strict=True)
        )
    )


@torch.inference_mode()
def evaluate_batch(model, once, ids, positions, target, depths=(1, 2, 4, 8)):
    base = model.base
    anchor, rope = shared_prefix(base, ids)
    draft = project(base, base.norm, base.blocks[-1](anchor, rope), positions)
    dense = score(draft, target, 0)
    result = {"dense": dense}
    control = once.predict(base, anchor, rope, 1, positions)
    result["once"] = score(control, target, 1)
    result["once_mix"] = score(torch.lerp(draft, control, 0.25), target, 1)
    for n, state in model.peer.passes(anchor, rope, max(depths)):
        if n not in depths:
            continue
        advice = project(base, model.peer.norm, state, positions)
        gains = model.gate(statistics(draft, advice, n))
        toward = score(torch.lerp(draft, advice, 0.25), target, 1)
        away = score(torch.lerp(draft, advice, -0.25), target, -1)
        result[f"peer_{n}"] = score(advice, target, 1)
        result[f"mix_{n}"] = toward
        result[f"gate_{n}"] = pick(choices(gains), dense, toward, away)
        result[f"signed_{n}"] = pick(choices(gains, signed=True), dense, toward, away)
    return result


def measure(model, once, windows):
    batches = []
    available = []
    for chunk in windows.split(2):
        ids = chunk[:, :-1]
        rows, cols = torch.meshgrid(torch.arange(len(chunk)), torch.arange(ids.size(1)), indexing="ij")
        positions = (rows.flatten(), cols.flatten())
        gold = chunk[:, 1:].flatten()
        visible = torch.arange(ids.size(1)) <= positions[1][:, None]
        available.append(((ids[positions[0]] == gold[:, None]) & visible).any(1))
        batches.append(evaluate_batch(model, once, ids, positions, gold))
    gold = windows[:, 1:]
    mask = torch.cat(available).view_as(gold)
    report = {}
    for name in batches[0]:
        loss, choice, action = [torch.cat(col).view_as(gold) for col in zip(*(b[name] for b in batches), strict=True)]
        if name == "dense":
            baseline, original = loss.double(), choice
        entry = summarize(loss.double(), choice, baseline, original, gold, mask)
        report[name] = dict(**entry, toward=int((action > 0).sum()), away=int((action < 0).sum()))
    return report


def load_models(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    model = load_peer_decoder(base, binding, args.output)
    once = load_peer(base, binding, args.output, "once")
    files = {k: digest(args.output / f"{k}.pt") for k in ("once", "repeat", "decision")}
    return model, once, identity, dict(binding=binding, files=files)


def run(args):
    output = args.output / "english.json"
    if output.exists():
        raise FileExistsError(output)
    model, once, identity, report = load_models(args)
    meta = load_sample(load_profile("sora"), args.data, identity)
    valid = read_rows(args.data, meta, "valid")
    order = np.random.default_rng(671).permutation(len(valid))[6000:6128]
    rows = torch.tensor(valid[order, :129], dtype=torch.long)
    if rows.shape != (128, 129):
        raise ValueError("Need 128 complete evaluation windows")
    report["results"] = measure(model, once, rows)
    atomic_json(output, report)
    for name, v in report["results"].items():
        print(
            name,
            round(v["delta"], 5),
            v["fixes"] - v["lost"],
            v["absent"]["fixes"] - v["absent"]["lost"],
            v["toward"],
            v["away"],
        )


if __name__ == "__main__":
    run(parser().parse_args())
