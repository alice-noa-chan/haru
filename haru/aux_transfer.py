"""Check a lighter training loss on unused pilot windows and recent web text."""

import json
from pathlib import Path

import numpy as np
import torch

from haru.aux_eval import evaluate, load_models
from haru.aux_train import LOW_WEIGHT, load_arm, parser
from haru.mix_trial import checksum
from haru.profiles import load_profile, verify_profile_data
from haru.reasoning_io import digest
from haru.recent_data import LENGTH, SNAPSHOT
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, verify_sample


def validation_rows(original_size, recent):
    original = np.random.default_rng(671).permutation(original_size)[7936:8000]
    rows = np.asarray(recent["first_valid_rows"], dtype=np.int64)
    if (
        len(original) != 64
        or rows.ndim != 1
        or len(rows) < 64
        or len(rows) != recent["valid"]["hosts"]
        or np.any(rows < 0)
        or np.any(rows >= recent["valid"]["windows"])
        or np.any(np.diff(rows) <= 0)
    ):
        raise ValueError("Need 64 unused rows and 64 distinct validation hosts")
    return original, np.random.default_rng(671).choice(rows, 64, replace=False)


def run(args):
    path = args.output / "transfer.json"
    if path.exists():
        raise FileExistsError(path)
    models, meta, report = load_models(args)
    settings = report["settings"]
    models[LOW_WEIGHT] = load_arm(args, settings, LOW_WEIGHT, models["dense"])
    report["training"][LOW_WEIGHT] = digest(args.output / LOW_WEIGHT / "train.json")
    recent_file = args.recent / "manifest.json"
    recent = json.loads(recent_file.read_bytes())
    hashes = verify_sample(args.recent, recent)
    verify_profile_data(load_profile("sora"), recent, hashes)
    if (
        recent["source_sha256"] != SNAPSHOT
        or hashes["tokenizer.json"] != settings["binding"]["tokenizer_sha256"]
        or recent["length"] != LENGTH
        or recent["vocab"] != meta["vocab"]
    ):
        raise ValueError("Wrong snapshot, window size or tokenizer")
    report["recent"] = digest(recent_file)
    pilot_rows, web_rows = validation_rows(meta["valid"]["windows"], recent)
    report["evaluation"] = {}
    for name, root, manifest, rows in (("pilot", args.data, meta, pilot_rows), ("june", args.recent, recent, web_rows)):
        windows = read_rows(root, manifest, "valid")
        result = evaluate(models, torch.tensor(windows[rows], dtype=torch.long))
        report["evaluation"][name] = dict(rows=checksum(rows), **result)
        print(settings["seed"], name, {k: round(v["delta_nll"], 6) for k, v in result["final"].items()}, flush=True)
    atomic_json(path, report)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--recent", type=Path, required=True)
    run(p.parse_args())
