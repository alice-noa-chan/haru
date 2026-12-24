"""Measure changes on fixed training and validation windows across Sora checkpoints."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.aux_train import inputs
from haru.aux_transfer import validation_rows
from haru.education_data import FINEWEB
from haru.joint_eval import load_arm
from haru.mix_trial import checksum
from haru.profiles import load_profile, verify_profile_data
from haru.reasoning_io import digest
from haru.recent_data import SNAPSHOT
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, verify_sample


def sample_rows(pool, count=128, exclude=()):
    candidates = np.asarray(pool, dtype=np.int64)
    if candidates.ndim != 1 or len(np.unique(candidates)) != len(candidates):
        raise ValueError("Each candidate must appear once")
    eligible = candidates[~np.isin(candidates, exclude)]
    if len(eligible) < count:
        raise ValueError("Too few independent windows")
    return np.random.default_rng(881).choice(eligible, count, replace=False)


def host_rows(meta, exclude=()):
    rows = np.asarray(meta["first_valid_rows"], dtype=np.int64)
    if (
        rows.ndim != 1
        or len(rows) != meta["valid"]["hosts"]
        or np.any(rows < 0)
        or np.any(rows >= meta["valid"]["windows"])
        or np.any(np.diff(rows) <= 0)
    ):
        raise ValueError("Need one ordered first window per validation host")
    return sample_rows(rows, exclude=exclude)


def training_rows(identity, size, boundary, continuation):
    order = np.random.default_rng(identity["seed"]).permutation(size)
    start = identity["batch"] * boundary
    stop = identity["batch"] * identity["updates"]
    extra = continuation.flatten()
    if not 0 < start < stop <= size or not np.isin(extra, order[stop:]).all() or len(np.unique(extra)) != len(extra):
        raise ValueError("Check the training boundary and continuation rows")
    return dict(previous=sample_rows(order[:start]), late=sample_rows(order[start:stop]), continuation=extra)


def compare(current, reference):
    change = current - reference
    if not np.isfinite(change).all() or change.ndim != 1 or len(change) < 2:
        raise ValueError("Need finite paired window losses")
    return dict(
        nll=float(current.mean()),
        delta=float(change.mean()),
        paired_se=float(change.std(ddof=1) / np.sqrt(len(change))),
        better=int((change < 0).sum()),
    )


@torch.inference_mode()
def score(model, rows):
    losses = []
    for batch in torch.tensor(rows, dtype=torch.long).split(4):
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), reduction="none")
        losses.append(loss.view_as(batch[:, 1:]).double().mean(dim=1).numpy())
    return np.concatenate(losses)


def checkpoint(base, path, identity, history, step):
    state = torch.load(path, weights_only=True, map_location="cpu")
    expected = [row for row in history if row["updates"] <= step]
    if (
        state["identity"] != identity
        or state["completed"] != step
        or state["history"] != expected
        or not expected
        or expected[-1]["updates"] != step
    ):
        raise ValueError("Checkpoint does not match the pilot history")
    model = copy.deepcopy(base)
    model.load_state_dict(state["model"])
    return model.eval()


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    base, meta, order, record = inputs(args)
    state = torch.load(args.base, weights_only=True, map_location="cpu")
    identity, history = state["identity"], state["history"]
    report = json.loads(args.base.with_name("report.json").read_bytes())
    if (
        report["history"] != history
        or report["order_sha256"] != identity["order"]
        or state["completed"] != identity["updates"]
        or report["updates"] != state["completed"]
        or report["validation_rows"] != identity["eval_rows"]
    ):
        raise ValueError("Use the matching pilot report")
    models = {"step5120": checkpoint(base, args.base.with_name("resume.pt"), identity, history, 5120)}
    paths = {"step5120": args.base.with_name("resume.pt"), "final": args.base, "dense": args.control / "dense.pt"}
    if args.late:
        models["step6080"] = checkpoint(base, args.late, identity, history, 6080)
        paths["step6080"] = args.late
    models["final"] = base.eval()
    models["dense"] = load_arm(paths["dense"], record, "dense", base)
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    batches = {k: (train, rows) for k, rows in training_rows(identity, len(train), 5120, order).items()}
    batches["pilot"] = valid, sample_rows(np.arange(identity["eval_rows"], len(valid)))
    manifests = {}
    for name, root, source in (("june", args.recent, SNAPSHOT), ("education", args.education, FINEWEB)):
        manifest = root / "manifest.json"
        info = json.loads(manifest.read_bytes())
        verify_profile_data(load_profile("sora"), info, verify_sample(root, info))
        if (
            info["source_sha256"] != source
            or info["length"] != meta["length"]
            or info["vocab"] != meta["vocab"]
            or info["sha256"]["tokenizer.json"] != identity["hashes"]["tokenizer.json"]
        ):
            raise ValueError("Wrong external validation source")
        if name == "education" and info["prior_samples"] != [digest(args.data / "manifest.json"), manifests["june"]]:
            raise ValueError("The education sample must exclude both earlier samples")
        manifests[name] = digest(manifest)
        exclude = validation_rows(len(valid), info)[1] if name == "june" else ()
        batches[name] = read_rows(root, info, "valid"), host_rows(info, exclude)

    results = {}
    for name, (table, rows) in batches.items():
        losses = {k: score(model, table[rows]) for k, model in models.items()}
        metrics = {k: compare(v, losses["final"]) for k, v in losses.items()}
        results[name] = dict(windows=len(rows), rows=checksum(rows), metrics=metrics)
        print(name, {k: round(v["delta"], 6) for k, v in metrics.items()}, flush=True)
    curve = {str(x["updates"]): x["nll"] for x in history}
    curve[str(state["completed"])] = report["final_nll"]
    atomic_json(
        args.output,
        dict(
            seed=identity["seed"],
            reference="final",
            pilot_validation=curve,
            monitor_rows=identity["eval_rows"],
            checkpoints={k: digest(v) for k, v in paths.items()},
            manifests=manifests,
            results=results,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "control", "data", "education", "recent", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--late", type=Path)
    run(parser.parse_args())
