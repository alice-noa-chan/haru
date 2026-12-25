"""Train matched Sora controls and quarter-strength reviewers on small CPU samples."""

import argparse
import copy
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from haru.architecture.vocabulary import JointReview
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic

ARMS = ("dense", "middle", "last")
# Start after the vocabulary study and give each experiment its own rows.
PLANS = {"scratch": (5432, 96, 0.0008), "continue": (5624, 48, 0.00005)}


def training_order(identity, size, plan):
    start, steps, _ = PLANS[plan]
    return unused_rows(identity, size, start + 2 * steps)[start:].reshape(steps, 2)


def make_arm(initial, arm, seed):
    if arm not in ARMS:
        raise ValueError("Unknown comparison arm")
    base = copy.deepcopy(initial).requires_grad_(True)
    torch.manual_seed(seed + 10000)
    return base if arm == "dense" else JointReview(base, arm)


def rate_scale(step, steps, decay_after=None):
    if decay_after is not None and not 8 <= decay_after < steps:
        raise ValueError("Start decay after warmup and before the last update")
    if decay_after is not None and step > decay_after:
        return 1 - 0.9 * (step - decay_after) / (steps - decay_after)
    return min(1, step / 8)


def fit(model, rows, order, lr, *, weight_decay=0.01, decay_after=None, after_update=None):
    base = model.base if isinstance(model, JointReview) else model
    groups = [dict(params=base.parameters(), peak=lr)]
    if isinstance(model, JointReview):
        groups.append(dict(params=model.reader.parameters(), peak=0.002))
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=weight_decay)
    losses = []
    model.train()
    for i, indices in enumerate(order):
        for group in optimizer.param_groups:
            group["lr"] = group["peak"] * rate_scale(i + 1, len(order), decay_after)
        batch = torch.as_tensor(rows[indices], dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        pred = model(batch[:, :-1])
        loss = F.cross_entropy(pred.flatten(0, 1), batch[:, 1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if after_update is not None:
            after_update(i + 1, model)
        if (i + 1) % 24 == 0:
            print(i + 1, round(sum(losses[-24:]) / 24, 5), flush=True)
    return losses


def run(args):
    profile = load_profile("sora")
    pilot, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    rows = read_rows(args.data, meta, "train")
    seed = identity["seed"]
    order = training_order(identity, len(rows), args.plan)
    _, steps, lr = PLANS[args.plan]
    torch.manual_seed(seed)
    initial = profile.build() if args.plan == "scratch" else pilot
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(
        binding=binding,
        seed=seed,
        plan=args.plan,
        order=checksum(order),
        steps=steps,
        batch=2,
        targets=order.size * meta["length"],
        base_lr=lr,
        reader_lr=0.002,
        warmup=8,
        torch=str(torch.__version__),
        threads=torch.get_num_threads(),
    )
    results = {}
    for arm in ARMS:
        print(args.plan, seed, arm, flush=True)
        model = make_arm(initial, arm, seed)
        start = time.perf_counter()
        history = fit(model, rows, order, lr)
        elapsed = time.perf_counter() - start
        if results and history[0] != results["dense"]["losses"][0]:
            raise RuntimeError("First predictions differ across arms")
        path = args.output / (arm + ".pt")
        save_atomic(path, dict(settings=settings, arm=arm, model=model.state_dict()))
        results[arm] = dict(
            parameters=sum(p.numel() for p in model.parameters()), seconds=elapsed, losses=history, sha256=digest(path)
        )
        del model
        print(arm, round(elapsed, 2), flush=True)
    atomic_json(args.output / "train.json", dict(settings=settings, results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--plan", choices=PLANS, required=True)
    run(p.parse_args())
