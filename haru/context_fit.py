"""Fit five small context reviewers using the same frozen English pilot."""

import argparse
import hashlib
from pathlib import Path

import torch

from haru.architecture.recurrence import SOURCES, ContextReview, observe, target_probability
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic


def fit(base, windows):
    heads = {}
    history = {}
    optimizers = {}
    for source in SOURCES:
        torch.manual_seed(647)
        head = ContextReview(source)
        heads[source] = head
        optimizers[source] = torch.optim.AdamW(head.parameters(), lr=0.01, betas=(0.9, 0.95))
        history[source] = {}
    for step, chunk in enumerate(windows.split(4), 1):
        with torch.no_grad():
            seen, _ = observe(base, chunk[:, :-1])
            gold = chunk[:, 1:].reshape(-1)
        for name, head in heads.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            prob = target_probability(seen, head.weights(seen), gold)
            loss = -prob.clamp_min(1e-30).log().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            if step in (1, 64, 128, 256):
                history[name][step] = loss.item()
        if step % 64 == 0:
            print("Finished update", step, flush=True)
    return heads, history


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    rows = read_rows(args.data, meta, "train")
    order = unused_rows(identity, len(rows), 1024)
    windows = torch.tensor(rows[order, :129], dtype=torch.long)
    if windows.shape != (1024, 129):
        raise ValueError("Need 1024 windows with at least 129 tokens each")
    args.output.mkdir(parents=True, exist_ok=False)
    heads, history = fit(base.eval(), windows)
    files = {}
    for name, head in heads.items():
        path = args.output / f"{name}.pt"
        save_atomic(path, dict(binding=binding, source=name, head=head.state_dict()))
        files[name] = digest(path)
    report = dict(
        binding=binding,
        base_seed=identity["seed"],
        initialization=647,
        parameters=sum(p.numel() for p in base.parameters()) + sum(p.numel() for p in heads["both"].parameters()),
        targets=1024 * 128,
        order=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
        heads=files,
        history=history,
    )
    atomic_json(args.output / "fit.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
