"""Compare pair-only and merged decisions with the frozen wide reviewer."""

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.architecture.duel import SOURCES, Duel
from haru.duel_trial import edits
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json
from haru.width_data import parser
from haru.width_public import load_heads, score_batch, score_questions


def load_duels(root, binding):
    report = json.loads((root / "duel.json").read_bytes())
    info = dict(binding=binding, trial=digest(root / "trial.json"))
    path = root / "duel.pt"
    if any(report[k] != v for k, v in info.items()) or report["weights"] != digest(path):
        raise ValueError("Pair comparison does not match the recorded width trial")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["info"] != info:
        raise ValueError("Wrong comparison checkpoint")
    heads = {}
    for name in SOURCES:
        head = Duel(name)
        head.load_state_dict(state["heads"][name])
        heads[name] = head.eval()
    return heads


def proposals(models, values, fields):
    heads, wide = models
    return edits(heads, wide, values, fields)


def run(args):
    path = args.output / ("duel-replication.json" if args.replicate else "duel-public.json")
    if path.exists():
        raise FileExistsError(path)
    tokfile = args.data / "tokenizer.json"
    base, _, binding = load_base(load_profile("sora"), args.base, tokfile)
    base.eval()
    models = load_duels(args.output, binding), load_heads(args.output, binding)["combined_32"]
    tok = Tokenizer.from_file(str(tokfile))
    tasks = score_questions(
        args,
        tok,
        lambda rows: score_batch(base, models, rows, proposals=proposals),
        {"combined": "wide", "merged": "wide", "context": "combined"},
    )
    atomic_json(path, dict(binding=binding, trial=digest(args.output / "duel.json"), tasks=tasks))


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--exclude", type=Path, required=True)
    p.add_argument("--replicate", action="store_true")
    run(p.parse_args())
