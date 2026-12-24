"""Fit decisions on observed intervention outcomes and select cutoffs on separate rows."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from haru.architecture.intervention import PRIOR, STATS, Decision
from haru.gate_cache import Examples, combine
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import save_atomic

# Feature set, target and whether explicit counterexamples are included.
ARMS = {
    "miss": ("full", "miss", True),
    "stats": ("stats", "benefit", True),
    "prior": ("prior", "benefit", True),
    "benefit": ("full", "benefit", True),
    "natural": ("full", "risk", False),
    "risk": ("full", "risk", True),
    "strength": ("full", "strength", True),
}
TESTS = ("english_test", "original", "irrelevant", "absent", "clean", "noise", "update", "swap")


def utility(batch):
    gain = (batch.nll[:, :1] - batch.nll).clamp(-4, 4)
    change = batch.top.float() - batch.top[:, :1].float()
    return gain + change


def objective(logits, batch, target):
    if target == "miss":
        return F.binary_cross_entropy_with_logits(logits.flatten(), (~batch.top[:, 0]).float())
    benefit = utility(batch)
    if target == "strength":
        adjusted = benefit + benefit.clamp_max(0)
        # Penalize regret and prefer a smaller intervention when outcomes are close.
        penalties = logits.new_tensor([0, 0.02, 0.04, 0.08])
        soft = ((adjusted - penalties) / 0.15).softmax(1)
        return F.cross_entropy(logits, soft)
    gain = benefit[:, -1]
    weight = 0.1 + gain.abs()
    if target == "risk":
        weight = weight * torch.where(gain < 0, 3.0, 1.0)
    labels = (gain > 0.02).float()
    return (weight * F.binary_cross_entropy_with_logits(logits.flatten(), labels, reduction="none")).mean()


def fit(ordinary, practice, arm, seed=233, steps=320):
    inputs, target, include = ARMS[arm]
    torch.manual_seed(seed)
    gate = Decision(ordinary.features.size(1) - STATS, inputs, 4 if target == "strength" else 1)
    gate.normalize_from(torch.cat([ordinary.features, practice.features]) if include else ordinary.features)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.008 if inputs == "stats" else 0.002)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):

        def sample(data, size):
            return data.take(torch.randint(len(data.features), (size,), generator=generator))

        batch = combine([sample(ordinary, 96), sample(practice, 32)]) if include else sample(ordinary, 128)
        opt.zero_grad(set_to_none=True)
        loss = objective(gate(batch.features), batch, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    return gate.eval()


def scores(logits):
    if logits.size(1) == 1:
        return logits[:, 0].sigmoid(), torch.full_like(logits[:, 0], 3, dtype=torch.long)
    return 1 - logits.softmax(1)[:, 0], 1 + logits[:, 1:].argmax(1)


def choose(pred, cutoff):
    confidence, action = pred
    return action * (confidence > cutoff)


def selected(values, actions):
    return values.gather(1, actions[:, None]).flatten()


def metrics(batch, actions, *, grouped=False):
    initial = batch.correct[:, 0]
    final = selected(batch.correct, actions)
    top = selected(batch.top, actions)
    nll = selected(batch.nll, actions)
    counts = torch.bincount(actions, minlength=4).tolist()
    result = dict(
        count=len(actions),
        actions=counts,
        correct=int(final.sum()),
        fixes=int((~initial & final).sum()),
        regressions=int((initial & ~final).sum()),
        top1=int(top.sum()),
        changed=int(selected(batch.changed, actions).sum()),
        nll=float(nll.double().mean()),
        delta_nll=float((nll - batch.nll[:, 0]).double().mean()),
    )
    if grouped:
        result["complete"] = int(final.view(-1, 4).all(1).sum())
    return result


def acceptable(report):
    return (
        report["delta_nll"] <= 0.001
        and report["regressions"] <= report["fixes"] + 2
        and sum(report["actions"][1:]) <= report["count"] * 0.02
    )


@torch.no_grad()
def calibrate(gate, ordinary, synthetic):
    language = scores(gate(ordinary.features))
    cases = scores(gate(synthetic.features))
    # A threshold of one always preserves the draft, including at saturated probabilities.
    best = None
    for threshold in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999, 1.0):
        stats = metrics(ordinary, choose(language, threshold))
        if not acceptable(stats):
            continue
        qa = metrics(synthetic, choose(cases, threshold))
        rank = (qa["fixes"] - 2 * qa["regressions"], qa["top1"], -stats["delta_nll"], threshold)
        if best is None or rank > best[0]:
            best = (rank, threshold, stats, qa)
    return dict(cutoff=best[1], english=best[2], cases=best[3])


@torch.no_grad()
def evaluate(sets, decision):
    return {
        name: metrics(sets[name], decision(sets[name]), grouped=name not in ("absent", "english_test"))
        for name in TESTS
    }


def run(root, output, seed=233):
    path = root / "examples.pt"
    state = torch.load(path, weights_only=True, map_location="cpu")
    sets = {name: Examples(**values) for name, values in state["sets"].items()}
    output.mkdir(parents=True, exist_ok=False)
    binding = {k: state[k] for k in ("base_seed", "binding", "reader_sha256")}
    report = dict(**binding, gate_seed=seed, updates=320, cache_sha256=digest(path), calibration={}, results={})
    gates = {}
    for arm in ARMS:
        gate = fit(sets["english_fit"], sets["fit"], arm, seed)
        rule = calibrate(gate, sets["english_calibrate"], sets["calibrate"])
        report["calibration"][arm] = rule
        gates[arm] = gate
        save_atomic(output / (arm + ".pt"), dict(**binding, arm=arm, gate=gate.state_dict(), cutoff=rule["cutoff"]))
    # All cutoffs and weights are fixed before any evaluation labels are read.
    results = report["results"]
    for name, index in (("dense", 0), ("quarter", 1), ("half", 2), ("always", 3)):
        results[name] = evaluate(sets, lambda b: torch.full((len(b.features),), index, dtype=torch.long))
    results["confidence"] = evaluate(sets, lambda b: 3 * (b.features[:, PRIOR] > state["cutoff"]).long())
    for arm, gate in gates.items():
        cutoff = report["calibration"][arm]["cutoff"]
        results[arm + "_raw"] = evaluate(sets, lambda b: choose(scores(gate(b.features)), 0.5))
        results[arm] = evaluate(sets, lambda b: choose(scores(gate(b.features)), cutoff))
        print(
            arm,
            cutoff,
            results[arm]["english_test"]["delta_nll"],
            [results[arm][key]["correct"] for key in TESTS[1:]],
            flush=True,
        )
    atomic_json(output / "gate.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=233)
    args = parser.parse_args()
    run(args.cache, args.output, args.seed)
