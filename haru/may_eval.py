"""Test the final continuations and the frozen pilot's own peer on new web hosts."""

import json
from pathlib import Path

import torch

from haru.architecture.reasoning import EFFORTS
from haru.fresh_long import STEPS, setup
from haru.fresh_trial import parser
from haru.joint_eval import token_scores
from haru.long_eval import RESULTS, assess, checkpoints
from haru.may_panel import load_panel
from haru.peer_measure import measure
from haru.reasoning_io import digest, load_peer, load_peer_decoder
from haru.runtime import atomic_json


def peer_files(folder, record, binding):
    files = dict(**record["fit"]["heads"], decision=record["decision"]["gate_sha256"])
    if (
        record["fit"]["binding"] != binding
        or record["decision"]["binding"] != binding
        or record["decision"]["peer_sha256"] != files["repeat"]
        or any(digest(folder / f"{key}.pt") != value for key, value in files.items())
    ):
        raise ValueError("Use the peer trained for this starting model")
    return files


def run(args):
    path = args.output / "may.json"
    if path.exists():
        raise FileExistsError(path)
    base, _, _, _, plans, context = setup(args)
    seed = context["settings"]["seed"]
    binding = context["settings"]["binding"]
    source = RESULTS / "may-panel.json"
    rows = load_panel(source, args.may, args.data / "tokenizer.json", context["sources"])
    previous = json.loads((RESULTS.parent / "peer" / f"english-{seed}.json").read_bytes())
    files = peer_files(args.peer, previous, binding)
    models = checkpoints(args, base, plans, context, STEPS[-1])
    initial = token_scores({"base": base.eval()}, rows, batch_size=4)
    result = assess(models, rows, initial)
    print(seed, "May half vs original", result["metrics"]["half"]["delta"], flush=True)

    # The gate and the peer are bound to the original pilot only.
    peer = load_peer_decoder(base, binding, args.peer)
    once = load_peer(base, binding, args.peer, "once")
    outcomes = measure(peer, once, torch.tensor(rows, dtype=torch.long))
    dense = outcomes["dense"]
    reference = result["metrics"]["base"]
    if abs(dense["nll"] - reference["nll"]) > 1e-6 or dense["correct"] != reference["correct"]:
        raise ValueError("The two starting model scores disagree")
    effort = {name: outcomes[f"gate_{depth}" if depth else "dense"] for name, depth in EFFORTS.items()}
    print(seed, "peer net correct", {k: v["correct"] - dense["correct"] for k, v in effort.items()}, flush=True)
    trained = {k: digest(args.output / k / f"step-{STEPS[-1]}.pt") for k in models}
    atomic_json(
        path,
        dict(
            seed=seed,
            panel=digest(source),
            binding=binding,
            final=trained,
            continuation=result,
            peer_files=files,
            effort=effort,
        ),
    )


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--may", type=Path, required=True)
    p.add_argument("--peer", type=Path, required=True)
    run(p.parse_args())
