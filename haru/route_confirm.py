"""Check whether training the router on top-choice errors improves its decisions."""

import json
from pathlib import Path

import torch

from haru.long_eval import RESULTS
from haru.may_panel import load_panel
from haru.reasoning_io import digest
from haru.route_data import collect, options, setup
from haru.route_eval import MAY_PANEL, metrics
from haru.route_fit import fit, load_router
from haru.runtime import atomic_json

CONFIRM = MAY_PANEL.with_name("confirm-panel.json")


def alternatives(data):
    wrong = (data["top"] != data["gold"].unsqueeze(-1)).float()
    return dict(error=fit(data["x"], wrong), joint=fit(data["x"], data["loss"] + wrong))


def opportunity(data):
    # These retrospective counts use the answers. No policy receives these masks.
    right = data["top"] == data["gold"].unsqueeze(-1)
    original = right[..., 0]
    changed = data["top"][..., 1:] != data["top"][..., :1]
    return dict(
        any_change=int(changed.any(-1).sum()),
        recoverable=int((~original & right[..., 1:].any(-1)).sum()),
        at_risk=int((original & changed.any(-1)).sum()),
        depth_disagreement=int((data["top"][..., 1:] != data["top"][..., 1:2]).any(-1).sum()),
    )


@torch.inference_mode()
def evaluate(policies, data):
    zero = torch.zeros_like(data["gold"])
    result = dict(dense=metrics(data, zero), medium=metrics(data, zero + 2))
    for name, router in policies.items():
        result[name] = metrics(data, router(data["x"], "xhigh"))
    return dict(targets=zero.numel(), opportunity=opportunity(data), results=result)


def run(args):
    target = args.output / "confirmation.json"
    if target.exists():
        raise FileExistsError(target)
    model, windows, info = setup(args)
    record = json.loads((args.output / "router.json").read_bytes())
    examples = args.output / "examples.pt"
    if digest(examples) != record["info"]["examples"]:
        raise ValueError("Training examples changed")
    saved = torch.load(examples, map_location="cpu", weights_only=True)
    if saved["info"] != info or not torch.equal(saved["data"]["gold"], windows[:, 1:]):
        raise ValueError("Wrong training split")
    policies = dict(nll=load_router(args.output, info["binding"], args.peer), **alternatives(saved["data"]))
    selected = set(json.loads(CONFIRM.read_bytes())["ids"])
    for earlier in (MAY_PANEL, RESULTS / "may-panel.json"):
        if selected.intersection(json.loads(earlier.read_bytes())["ids"]):
            raise ValueError("Confirmation host was used before")
    sample = load_panel(CONFIRM, args.may, args.data / "tokenizer.json", info["sources"])
    result = evaluate(policies, collect(model, torch.tensor(sample, dtype=torch.long)))
    atomic_json(target, dict(info=info, panel=digest(CONFIRM), examples=record["info"]["examples"], **result))
    print(info["seed"], result["opportunity"], {k: v["correct"] for k, v in result["results"].items()}, flush=True)


if __name__ == "__main__":
    p = options(__doc__)
    p.add_argument("--may", type=Path, required=True)
    run(p.parse_args())
