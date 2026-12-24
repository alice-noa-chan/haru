"""Fit matched candidate heads on a single frozen pass over English text."""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.candidates import COUNT, SOURCES, CandidateHead, correction, extract
from haru.context_measure import summarize
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic


class Examples(NamedTuple):
    values: torch.Tensor
    fields: torch.Tensor
    target: torch.Tensor
    old_loss: torch.Tensor
    seen: torch.Tensor

    def take(self, indices):
        return Examples(*(x[indices] for x in self))


@torch.no_grad()
def collect(base, windows, *, count=COUNT):
    parts = []
    for batch in windows.split(2):
        ids = batch[:, :-1]
        logits, tokens, values, fields = extract(base, ids, count=count)
        gold = batch[:, 1:].reshape(-1)
        old_loss = F.cross_entropy(logits.flatten(0, 1), gold, reduction="none")
        matches = tokens == gold[:, None]
        target = matches.long().argmax(1).masked_fill(~matches.any(1), -1)
        visible = torch.arange(ids.size(1)) <= torch.arange(ids.size(1))[:, None]
        seen = ((batch[:, 1:, None] == ids[:, None, :]) & visible).any(-1).flatten()
        parts.append(Examples(values, fields, target, old_loss, seen))
    return Examples(*(torch.cat(column) for column in zip(*parts, strict=True)))


def gains(data, delta):
    change = correction(data.values, delta)
    index = data.target.clamp_min(0)
    return change.gather(1, index[:, None]).flatten().masked_fill(data.target < 0, 0)


def fit(train, source, epochs=4):
    torch.manual_seed(472)
    head = CandidateHead(source)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.005, betas=(0.9, 0.95))
    for _ in range(epochs):
        for idx in torch.randperm(len(train.target)).split(256):
            data = train.take(idx)
            optimizer.zero_grad(set_to_none=True)
            delta, risk = head(data.fields)
            bce = F.binary_cross_entropy_with_logits(risk, (data.target != 0).float())
            loss = -gains(data, delta).mean() + bce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
    return head.eval()


@torch.inference_mode()
def evaluate(head, data, width):
    expected = data.target.view(-1, width)
    original = torch.zeros_like(expected)
    baseline = data.old_loss.view_as(expected).double()
    mask = data.seen.view_as(expected)
    delta, risk = head(data.fields)
    wrong = data.target != 0
    accept = risk > 0
    report = dict(
        error_brier=float((risk.sigmoid() - wrong.float()).square().mean()),
        accepted=int(accept.sum()),
        flagged_errors=int((accept & wrong).sum()),
        flagged_correct=int((accept & ~wrong).sum()),
    )
    for name, edits in (("always", delta), ("guard", delta * accept[:, None])):
        loss = baseline - gains(data, edits).view_as(baseline).double()
        prediction = (data.values + edits).argmax(-1).view_as(expected)
        report[name] = summarize(loss, prediction, baseline, original, expected, mask)
    return report


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    base.eval()
    meta = load_sample(profile, args.data, identity)
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    order = unused_rows(identity, len(train), 6656)[6400:]
    sample = np.random.default_rng(671).permutation(len(valid))[6400:6528]
    if len(sample) != 128 or meta["length"] < 128:
        raise ValueError("Need 128 validation rows and 128 targets per window")
    args.output.mkdir(parents=True, exist_ok=False)
    practice = collect(base, torch.tensor(train[order, :129], dtype=torch.long))
    print("Collected training features", flush=True)
    test = collect(base, torch.tensor(valid[sample, :129], dtype=torch.long))
    print("Collected validation features", flush=True)
    prior = (practice.target != 0).float().mean()
    report = dict(
        binding=binding,
        seed=identity["seed"],
        train=checksum(order),
        validation=checksum(sample),
        train_targets=len(practice.target),
        targets=len(test.target),
        correct=int((test.target == 0).sum()),
        outside=int((test.target < 0).sum()),
        nll=test.old_loss.double().mean().item(),
        error_rate=prior.item(),
        constant_brier=((test.target.ne(0).float() - prior) ** 2).mean().item(),
        heads={},
    )
    for source in SOURCES:
        head = fit(practice, source)
        result = evaluate(head, test, 128)
        path = args.output / f"{source}.pt"
        save_atomic(path, dict(binding=binding, source=source, head=head.state_dict()))
        params = sum(p.numel() for p in head.parameters()) + sum(p.numel() for p in base.parameters())
        report["heads"][source] = dict(sha256=digest(path), parameters=params, **result)
        print(
            source,
            [(round(result[k]["delta"], 6), result[k]["fixes"], result[k]["lost"]) for k in ("always", "guard")],
            flush=True,
        )
    atomic_json(args.output / "english.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(p.parse_args())
