"""Separate peer suggestions from changes lost during blending and gating."""

import json
from pathlib import Path

import torch

from haru.architecture.peer_route import DEPTHS
from haru.may_panel import load_panel
from haru.reasoning_io import digest
from haru.route_confirm import CONFIRM, opportunity
from haru.route_data import collect, options, setup
from haru.runtime import atomic_json


def count(data):
    target = data["gold"].unsqueeze(-1)
    original = data["top"][..., :1] == target
    correct = dict(raw=data["raw"] == target, blended=data["blended"] == target, gated=data["top"][..., 1:] == target)
    if not torch.equal(
        torch.where(data["accepted"][..., 1:], data["blended"], data["top"][..., :1]), data["top"][..., 1:]
    ):
        raise ValueError("The gate must keep the draft or choose the blend")
    fixed = {}
    available = {}
    for stage, right in correct.items():
        fixes = ~original & right
        lost = original & ~right
        fixed[stage] = {
            str(d): dict(fixes=int(fixes[..., i].sum()), lost=int(lost[..., i].sum())) for i, d in enumerate(DEPTHS[1:])
        }
        available[stage] = dict(recoverable=int(fixes.any(-1).sum()), at_risk=int(lost.any(-1).sum()))
    raw = correct["raw"].any(-1)
    blended = correct["blended"].any(-1)
    wrong = ~original.squeeze(-1)
    return dict(
        fixed=fixed,
        available=available,
        raw_only=int((wrong & raw & ~blended).sum()),
        blend_only=int((wrong & blended & ~raw).sum()),
    )


def run(args):
    path = args.output / "stages.json"
    if path.exists():
        raise FileExistsError(path)
    model, _, info = setup(args)
    prior = args.output / "confirmation.json"
    previous = json.loads(prior.read_bytes())
    if previous["info"] != info or previous["panel"] != digest(CONFIRM):
        raise ValueError("Use the original confirmation sample and peer")
    windows = load_panel(CONFIRM, args.may, args.data / "tokenizer.json", info["sources"])
    data = collect(model, torch.tensor(windows, dtype=torch.long), trace_proposals=True)
    if opportunity(data) != previous["opportunity"]:
        raise ValueError("The gated predictions did not reproduce the previous counts")
    report = count(data)
    print(info["seed"], report["available"], flush=True)
    atomic_json(path, dict(confirmation=digest(prior), **report))


if __name__ == "__main__":
    p = options(__doc__)
    p.add_argument("--may", type=Path, required=True)
    run(p.parse_args())
