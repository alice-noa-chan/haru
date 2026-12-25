"""Save two-pass peer outcomes separately for fitting and evaluation."""

import json
from pathlib import Path

import torch

from haru.architecture.peer import project, shared_prefix
from haru.architecture.peer_blend import STRENGTHS, candidates
from haru.architecture.peer_gate import choices
from haru.fresh_trial import sources
from haru.long_eval import RESULTS, panel_rows
from haru.may_panel import load_panel
from haru.reasoning_io import digest
from haru.route_data import options, setup
from haru.runtime import atomic_json
from haru.v4_pilot import save_atomic

PANEL = RESULTS.parent / "blend/panel.json"


@torch.inference_mode()
def collect(model, windows):
    batches = []
    for rows in windows.split(4):
        ids, gold = rows[:, :-1], rows[:, 1:]
        base = model.base
        anchor, rope = shared_prefix(base, ids)
        draft = project(base, base.norm, base.blocks[-1](anchor, rope))
        advice = model.peer.predict(base, anchor, rope, 2)
        features, log_z = candidates(draft, advice)
        old = choices(model.gate(features["stats"]))
        target = gold.unsqueeze(-1)
        # A single gather per endpoint is enough for every strength.
        logits = torch.lerp(
            draft.float().gather(-1, target), advice.float().gather(-1, target), log_z.new_tensor(STRENGTHS)
        )
        batches.append(dict(**features, gold=gold, loss=log_z - logits, gate=(old > 0).long() * STRENGTHS.index(0.25)))
    data = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    if any(not t.isfinite().all() for t in data.values()):
        raise ValueError("Non-finite peer examples")
    return data


def run(args):
    model, train, info = setup(args)
    extra, _ = sources(args)
    meta = json.loads((args.data / "manifest.json").read_bytes())
    samples = panel_rows(args, meta, extra, info)
    samples["may"] = load_panel(PANEL, args.may, args.data / "tokenizer.json", info["sources"])
    args.output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, rows in dict(train=train, **samples).items():
        data = collect(model, torch.as_tensor(rows, dtype=torch.long))
        path = args.output / f"{name}.pt"
        save_atomic(path, dict(info=info, split=name, data=data))
        files[name] = dict(sha256=digest(path), targets=data["gold"].numel())
        print(info["seed"], name, files[name]["targets"], flush=True)
    atomic_json(
        args.output / "data.json",
        dict(
            info=info,
            files=files,
            strengths=list(STRENGTHS),
            development=digest(RESULTS / "panels.json"),
            may=digest(PANEL),
        ),
    )


if __name__ == "__main__":
    p = options(__doc__)
    p.add_argument("--may", type=Path, required=True)
    run(p.parse_args())
