"""Replay routing decisions on held-out outcomes and compare equal-cost allocation."""

import json
from pathlib import Path

import torch

from haru.architecture.peer_route import COST, DEPTHS
from haru.architecture.reasoning import EFFORTS
from haru.fresh_trial import sources
from haru.long_eval import RESULTS, panel_rows
from haru.may_panel import load_panel
from haru.reasoning_io import digest
from haru.route_data import collect, options, setup
from haru.route_fit import load_router
from haru.runtime import atomic_json

MAY_PANEL = RESULTS.parent / "route/may-panel.json"


def metrics(data, index):
    def select(key):
        return data[key].gather(-1, index.unsqueeze(-1)).squeeze(-1)

    losses = data["loss"].double()
    selected = select("loss").double()
    right = select("top") == data["gold"]
    before = data["top"][..., 0] == data["gold"]
    counts = torch.bincount(index.flatten(), minlength=len(DEPTHS))
    # The expected loss of a uniformly shuffled assignment has no Monte Carlo noise.
    shuffled = losses.mean((0, 1)) @ (counts.double() / index.numel())
    delta = (selected - losses[..., 0]).mean(1)
    return dict(
        nll=selected.mean().item(),
        delta=delta.mean().item(),
        paired_se=(delta.std() / len(delta) ** 0.5).item(),
        vs_medium=(selected - losses[..., 2]).mean().item(),
        vs_shuffled=(selected.mean() - shuffled).item(),
        correct=int(right.sum()),
        fixes=int((right & ~before).sum()),
        regressions=int((~right & before).sum()),
        accepted=int(select("accepted").sum()),
        passes=float(counts @ torch.tensor(DEPTHS)) / index.numel(),
        counts=counts.tolist(),
    )


@torch.inference_mode()
def evaluate(router, data):
    fixed = {}
    routed = {}
    for i, name in enumerate(EFFORTS):
        fixed[name] = metrics(data, torch.full_like(data["gold"], i))
        if i:
            routed[name] = metrics(data, router(data["x"], name))
    free = metrics(data, router(data["x"], "xhigh", cost=0.0))
    primary = routed["xhigh"]
    passes = primary["delta"] < 0 and primary["vs_medium"] <= 0 and primary["passes"] < 2
    return dict(targets=data["gold"].numel(), fixed=fixed, routed=routed, free=free, passes=passes)


def run(args):
    path = args.output / "evaluation.json"
    if path.exists():
        raise FileExistsError(path)
    model, _, info = setup(args)
    record = json.loads((args.output / "router.json").read_bytes())
    if any(record["info"][k] != v for k, v in info.items()):
        raise ValueError("Use the original routing data")
    router = load_router(args.output, info["binding"], args.peer)
    extra, _ = sources(args)
    meta = json.loads((args.data / "manifest.json").read_bytes())
    samples = panel_rows(args, meta, extra, info)
    samples["may"] = load_panel(MAY_PANEL, args.may, args.data / "tokenizer.json", info["sources"])
    reports = {}
    for name, rows in samples.items():
        data = collect(model, torch.tensor(rows, dtype=torch.long))
        reports[name] = data
        print(info["seed"], name, "complete", flush=True)
    dev = {k: torch.cat([reports[src][k] for src in ("pilot", "education", "june")]) for k in reports["pilot"]}
    results = {k: evaluate(router, d) for k, d in dict(**reports, development=dev).items()}
    atomic_json(
        path,
        dict(
            info=info,
            router=record["sha256"],
            cost=COST,
            panels=digest(RESULTS / "panels.json"),
            may=digest(MAY_PANEL),
            results=results,
        ),
    )


if __name__ == "__main__":
    p = options(__doc__)
    p.add_argument("--may", type=Path, required=True)
    run(p.parse_args())
