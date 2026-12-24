"""Confirm the saved policies and test a weak edit on a disjoint English slice."""

from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.intervention import STATS, STRENGTHS, Decision
from haru.gate_cache import Examples, collect
from haru.gate_transfer import actions, load_models, parser
from haru.gate_trial import metrics, scores, selected
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, save_atomic


def fit_weak(data, cal, seed, *, action=1):
    """Optimize a binary choice between the draft and a specified edit strength."""
    torch.manual_seed(seed)
    gate = Decision(data.features.size(1) - STATS, "full")
    gate.normalize_from(data.features)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.001)
    gain = data.nll[:, 0] - data.nll[:, action]
    for _ in range(320):
        rows = torch.randint(len(gain), (128,))
        logits = gate(data.features[rows]).flatten()
        weight = gain[rows].abs()
        loss = F.binary_cross_entropy_with_logits(logits, (gain[rows] > 0).float(), weight=weight)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        confidence = scores(gate(cal.features))[0]
        options = []
        for value in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0):
            m = metrics(cal, action * (confidence > value).long())
            options.append((m["delta_nll"], -m["correct"], -value))
        cutoff = -min(options)[2]
    return gate.eval(), cutoff


def summarize(data, decisions, width):
    result = metrics(data, decisions)
    deltas = selected(data.nll, decisions) - data.nll[:, 0]
    rows = deltas.double().view(-1, width).mean(1)
    result["row_se"] = float(rows.std() / len(rows) ** 0.5)
    result["rows_better"] = int((rows < 0).sum())
    return result


def ceilings(data):
    # This diagnostic is intentionally separate from the policy inputs and live scores.
    wrong = ~data.top[:, 0]
    available = wrong & data.top[:, 1:].any(1)
    return dict(
        draft_errors=int(wrong.sum()),
        recoverable=int(available.sum()),
        full_edit_fixes=int((wrong & data.top[:, -1]).sum()),
        full_edit_harms=int((~wrong & ~data.top[:, -1]).sum()),
        minimum_nll=float(data.nll.min(1).values.double().mean()),
    )


def run(args):
    if args.output.exists():
        raise ValueError("Choose a fresh output folder")
    base, reader, gates, info = load_models(args)
    seed = info["base_seed"]
    if args.tokenizer.resolve() != (args.data / "tokenizer.json").resolve():
        raise ValueError("Use the verified sample tokenizer")
    base_state = torch.load(args.base, map_location="cpu", weights_only=True)
    meta = load_sample(load_profile("sora"), args.data, base_state["identity"])
    del base_state
    source = args.root / f"gate-{seed}" / "examples.pt"
    training = torch.load(source, map_location="cpu", weights_only=True)
    if training["binding"] != info["binding"] or training["reader_sha256"] != info["reader_sha256"]:
        raise ValueError("Use the matching frozen predictions")
    args.output.mkdir(parents=True, exist_ok=False)
    weak = {}
    for init in (233, 997):
        gate, cutoff = fit_weak(
            Examples(**training["sets"]["english_fit"]), Examples(**training["sets"]["english_calibrate"]), init
        )
        weak[init] = (gate, cutoff)
        save_atomic(
            args.output / f"weak-{init}.pt",
            dict(binding=info["binding"], reader_sha256=info["reader_sha256"], gate=gate.state_dict(), cutoff=cutoff),
        )
    del training
    valid = read_rows(args.data, meta, "valid")
    rows = np.random.default_rng(671).permutation(len(valid))[1152:1408]
    if len(rows) != 256:
        raise ValueError("Insufficient fresh English validation data")
    data = collect(base, reader, valid[rows], True, with_context=True)
    width = base.cfg.width
    features = data.features[:, : STATS + width]
    context = data.features[:, STATS + width :]
    with torch.no_grad():
        decisions = actions(gates, features, context, reader.cutoff)
        decisions["quarter"] = torch.ones_like(decisions["dense"])
        decisions["quarter_confidence"] = decisions["confidence"].clamp_max(1)
        for init, (gate, cutoff) in weak.items():
            decisions[f"weak_{init}"] = (gate(features).flatten().sigmoid() > cutoff).long()
            decisions[f"quarter_risk_{init}"] = decisions[f"risk_{init}"].clamp_max(1)
    results = {name: summarize(data, selection, 96) for name, selection in decisions.items()}
    report = dict(
        **info,
        training_cache=digest(source),
        validation_rows=len(rows),
        targets=len(data.features),
        strengths=STRENGTHS,
        weak_cutoffs={str(k): c for k, (_, c) in weak.items()},
        results=results,
        hindsight_only=ceilings(data),
    )
    print(seed, report["hindsight_only"], flush=True)
    print({k: (v["fixes"], v["regressions"], round(v["delta_nll"], 6)) for k, v in results.items()}, flush=True)
    atomic_json(args.output / "confirm.json", report)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--data", type=Path, required=True)
    run(p.parse_args())
