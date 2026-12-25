"""Collect dense features and the realized effects of four frozen peer depths."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.peer import project, shared_prefix
from haru.architecture.peer_gate import choices, revise, statistics
from haru.architecture.peer_route import DEPTHS, features
from haru.fresh_trial import sources
from haru.may_eval import peer_files
from haru.mix_trial import checksum
from haru.peer_fit import parser, training_windows
from haru.reasoning_io import digest, load_peer_decoder
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, save_atomic


@torch.inference_mode()
def collect(model, windows, *, trace_proposals=False):
    batches = []
    for rows in windows.split(4):
        ids, gold = rows[:, :-1], rows[:, 1:]
        base = model.base
        anchor, rope = shared_prefix(base, ids)
        final = base.blocks[-1](anchor, rope)
        draft = project(base, base.norm, final)
        x = features(ids, anchor, final, draft)
        loss, top, actions = [], [], []
        raw, blended = [], []

        def record(scores, accepted):
            nll = F.cross_entropy(scores.flatten(0, 1), gold.flatten(), reduction="none")
            loss.append(nll.view_as(gold))
            top.append(scores.argmax(-1))
            actions.append(accepted)

        record(draft, torch.zeros_like(ids, dtype=torch.bool))
        for depth, state in model.peer.passes(anchor, rope, DEPTHS[-1]):
            advice = project(base, model.peer.norm, state)
            if trace_proposals:
                raw.append(advice.argmax(-1))
                blended.append(torch.lerp(draft, advice, 0.25).argmax(-1))
            amount = choices(model.gate(statistics(draft, advice, depth)))
            record(revise(draft, advice, amount), amount > 0)
        batches.append(
            dict(
                x=x, gold=gold, loss=torch.stack(loss, -1), top=torch.stack(top, -1), accepted=torch.stack(actions, -1)
            )
        )
        if trace_proposals:
            batches[-1].update(raw=torch.stack(raw, -1), blended=torch.stack(blended, -1))
    result = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    if not all(torch.isfinite(result[k]).all() for k in ("x", "loss")):
        raise ValueError("Non-finite peer data")
    return result


def setup(args):
    # Start directly after the 384 pilot-source rows in the 192-update comparison.
    base, binding, original, order = training_windows(args.base, args.data, 8160, 128)
    seed = torch.load(args.base, map_location="cpu", weights_only=True)["identity"]["seed"]
    previous = Path(__file__).resolve().parents[1] / "results" / "peer" / f"english-{seed}.json"
    files = peer_files(args.peer, json.loads(previous.read_bytes()), binding)
    model = load_peer_decoder(base, binding, args.peer)
    extra, hashes = sources(args)
    rng = np.random.default_rng(391 + seed)
    tables = [original]
    orders = dict(pilot=order)
    for key, count in (("education", 115), ("june", 13)):
        root, meta = extra[key]
        rows = read_rows(root, meta, "train")
        indices = rng.choice(len(rows), count, replace=False)
        orders[key] = checksum(indices)
        tables.append(torch.tensor(rows[indices, :129], dtype=torch.long))
    windows = torch.cat(tables)
    if len(torch.unique(windows, dim=0)) != 256:
        raise ValueError("Repeated routing examples")
    info = dict(seed=seed, binding=binding, files=files, sources=hashes, orders=orders)
    return model, windows, info


def options(description):
    p = parser()
    p.description = description
    for key in ("education", "recent", "peer"):
        p.add_argument("--" + key, type=Path, required=True)
    return p


def run(args):
    model, windows, info = setup(args)
    args.output.mkdir(parents=True, exist_ok=False)
    data = collect(model, windows)
    path = args.output / "examples.pt"
    save_atomic(path, dict(info=info, data=data))
    means = data["loss"].double().mean((0, 1))
    print(info["seed"], means.tolist(), flush=True)
    atomic_json(
        args.output / "examples.json",
        dict(
            info=info,
            sha256=digest(path),
            targets=data["gold"].numel(),
            losses=means.tolist(),
            accepted=data["accepted"].sum((0, 1)).tolist(),
        ),
    )


if __name__ == "__main__":
    run(options(__doc__).parse_args())
