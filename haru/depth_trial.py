"""Learn when the frozen hybrid path should stop and score the actual routed decoder."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.depth import DepthPolicy, routed_logits
from haru.architecture.reasoning import EFFORTS
from haru.gate_data import english_indices
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_review, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, save_atomic

DEPTHS = tuple(EFFORTS.values())


def losses(logits, gold):
    nll = F.cross_entropy(logits.flatten(0, 1), gold.flatten(), reduction="none")
    return nll.view_as(gold), logits.argmax(2)


@torch.no_grad()
def trace(model, rows):
    # Reuse a trajectory only to construct fixed-depth targets.
    collected = []
    for batch in rows.split(4):
        anchor, draft, rope = model.draft_state(batch[:, :-1])
        gold = batch[:, 1:]
        labels = [losses(model.base.readout(draft, rope), gold)]
        for step, (state, _, _, _) in enumerate(model.refinements(anchor, draft, rope, 8), 1):
            if step in DEPTHS:
                labels.append(losses(model.base.readout(state, rope), gold))
        nll, pred = zip(*labels, strict=True)
        collected.append((draft, torch.stack(nll, -1), torch.stack(pred, -1)))
    return tuple(torch.cat(x) for x in zip(*collected, strict=True))


def fit(features, nll, target, seed=377):
    torch.manual_seed(seed)
    policy = DepthPolicy(features.size(-1))
    opt = torch.optim.AdamW(policy.parameters(), lr=0.0015)
    x = features.flatten(0, 1)
    gain = (nll[:, :, 0:1] - nll).flatten(0, 1)
    for _ in range(240):
        ids = torch.randint(len(x), (128,))
        prediction = policy(x[ids])
        if target == "best":
            loss = F.cross_entropy(prediction, gain[ids].argmax(1))
        elif target == "gain":
            loss = F.mse_loss(prediction[:, 1:], (100 * gain[ids, 1:]).clamp(-5, 5))
        else:
            raise ValueError("Unknown depth objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return policy.eval()


def metrics(nll, pred, gold, ref, limits, passes):
    correct = pred == gold
    original = ref[1] == gold
    paired = (nll - ref[0]).double().mean(1)
    return dict(
        nll=float(nll.double().mean()),
        delta_nll=float(paired.mean()),
        paired_se=float(paired.std() / len(paired) ** 0.5),
        correct=int(correct.sum()),
        fixes=int((correct & ~original).sum()),
        regressions=int((original & ~correct).sum()),
        mean_depth=float(limits.float().mean()),
        depths=[int((limits == k).sum()) for k in DEPTHS],
        executed_passes_per_batch=float(np.mean(passes)),
    )


@torch.no_grad()
def routed(model, rows, policy, price, reference):
    values = []
    for batch in rows.split(4):
        logits, limits, passes = routed_logits(model, batch[:, :-1], policy, price=price)
        values.append((*losses(logits, batch[:, 1:]), limits, passes))
    nll, pred, limits, passes = zip(*values, strict=True)
    return metrics(torch.cat(nll), torch.cat(pred), rows[:, 1:], reference, torch.cat(limits), passes)


@torch.no_grad()
def choose_price(policy, features, nll):
    # Use fixed-depth outcomes only for calibration. A routed test pass is always recomputed.
    candidates = []
    for price in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0):
        decision = (policy(features) - price * policy.budgets).argmax(-1)
        avg = float(policy.budgets[decision].float().mean())
        value = float(nll.gather(2, decision.unsqueeze(-1)).double().mean())
        candidates.append(dict(price=price, mean_depth=avg, nll=value))
    eligible = [x for x in candidates if x["mean_depth"] <= 2]
    return min(eligible, key=lambda x: (x["nll"], x["mean_depth"])), candidates


@torch.no_grad()
def time_paths(model, rows, policies):
    ids = rows[:1, :-1]
    paths = {key: (lambda k=key: model(ids, effort=k, positions=(slice(None), -1))) for key in EFFORTS}
    paths["adaptive"] = lambda: model(ids, effort="xhigh", adaptive=True, positions=(slice(None), -1))
    for name, (policy, price) in policies.items():
        paths[name] = lambda p=policy, c=price: routed_logits(model, ids, p, price=c, positions=(slice(None), -1))[0]
    samples = {key: [] for key in paths}
    names = list(paths)
    for i in range(8):
        for key in names[i:] + names[:i]:
            start = perf_counter()
            paths[key]()
            elapsed = 1000 * (perf_counter() - start)
            if i:
                samples[key].append(elapsed)
    return {k: median(v) for k, v in samples.items()}


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    model = load_review(base, binding, args.review).eval().requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=False)
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    indices = english_indices(identity, len(train), len(valid))

    def data(name):
        source = valid if name == "test" else train
        return torch.tensor(source[indices[name], :97].astype(np.int64))

    x, y, _ = trace(model, data("fit"))
    cx, cy, _ = trace(model, data("calibrate"))
    policies = {}
    report = dict(
        binding=binding,
        review_sha256=digest(args.review),
        seed=identity["seed"],
        threads=torch.get_num_threads(),
        train_targets=x.size(0) * x.size(1),
        calibration={},
        test={},
    )
    for key in ("best", "gain"):
        policy = fit(x, y, key)
        best, curve = choose_price(policy, cx, cy)
        report["calibration"][key] = dict(selected=best, curve=curve)
        policies[key] = (policy, 0.0)
        policies[key + "_priced"] = (policy, best["price"])
        save_atomic(
            args.output / (key + ".pt"),
            dict(
                binding=binding, review_sha256=report["review_sha256"], policy=policy.state_dict(), price=best["price"]
            ),
        )
        print(key, best, flush=True)
    rows = data("test")
    gold = rows[:, 1:]
    report["test_targets"] = gold.numel()
    _, nll, pred = trace(model, rows)
    ref = nll[:, :, 0], pred[:, :, 0]
    for i, (name, steps) in enumerate(EFFORTS.items()):
        report["test"][name] = metrics(nll[:, :, i], pred[:, :, i], gold, ref, torch.full_like(gold, steps), [steps])
    for key, (policy, price) in policies.items():
        result = routed(model, rows, policy, price, ref)
        report["test"][key] = result
        print(key, result, flush=True)
    with torch.no_grad():
        values = []
        for batch in rows.split(4):
            logits = model(batch[:, :-1], effort="xhigh", adaptive=True)
            values.append(losses(logits, batch[:, 1:]))
        loss, pred = map(torch.cat, zip(*values, strict=True))
        result = metrics(loss, pred, gold, ref, torch.zeros_like(gold), [0])
        for key in ("depths", "mean_depth", "executed_passes_per_batch"):
            result.pop(key)
        report["test"]["adaptive"] = result
    report["median_ms"] = time_paths(model, rows, policies)
    atomic_json(args.output / "depth.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "review", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
