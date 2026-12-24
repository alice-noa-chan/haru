"""Separate the effect of joint training from the effect of applying a suggestion."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.joint_trial import ARMS, make_arm, training_order
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.transfer_probe import compare
from haru.v4_pilot import read_rows


def load_arm(path, report, arm, pilot):
    settings = report["settings"]
    if digest(path) != report["results"][arm]["sha256"]:
        raise ValueError("Joint checkpoint digest mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["settings"] != settings or state["arm"] != arm:
        raise ValueError("Use a checkpoint from the same run and arm")
    model = make_arm(pilot, arm, settings["seed"])
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


def load_trial(args):
    profile = load_profile("sora")
    pilot, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    report = json.loads((args.run / "train.json").read_bytes())
    settings = report["settings"]
    order = training_order(identity, meta["train"]["windows"], settings["plan"])
    if settings["binding"] != binding or settings["seed"] != identity["seed"] or settings["order"] != checksum(order):
        raise ValueError("Training record does not match the pilot")
    models = {arm: load_arm(args.run / (arm + ".pt"), report, arm, pilot) for arm in ARMS}
    if settings["plan"] == "continue":
        models["pilot"] = pilot.eval()
    return models, meta, dict(settings=settings, train_sha256=digest(args.run / "train.json"))


def predictions(models, ids, positions=None):
    for key, model in models.items():
        if key in ("middle", "last"):
            draft, active = model(ids, positions=positions, compare=True)
            yield key + "_off", draft
            yield key, active
        else:
            yield key, model(ids, positions=positions)


def paired(losses, predictions, target, name, reference):
    diff = (losses[name] - losses[reference]).mean(axis=1)
    return dict(
        **compare(predictions[name], predictions[reference], target),
        nll=float(losses[name].mean()),
        delta_nll=float(diff.mean()),
        paired_se=float(diff.std(ddof=1) / np.sqrt(len(diff))),
        better_rows=int((diff < 0).sum()),
    )


@torch.inference_mode()
def token_scores(models, rows, batch_size=2):
    tokens = torch.as_tensor(rows, dtype=torch.long)
    losses, top = {}, {}
    for chunk in tokens.split(batch_size):
        for key, scores in predictions(models, chunk[:, :-1]):
            targets = chunk[:, 1:]
            nll = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction="none")
            losses.setdefault(key, []).append(nll.reshape_as(targets).double().numpy())
            top.setdefault(key, []).append(scores.argmax(-1).numpy())
    losses = {k: np.concatenate(v) for k, v in losses.items()}
    top = {k: np.concatenate(v) for k, v in top.items()}
    if not all(np.isfinite(v).all() for v in losses.values()):
        raise ValueError("Non-finite token loss")
    return losses, top, tokens[:, 1:].numpy()


def evaluate(models, rows):
    losses, top, targets = token_scores(models, rows)

    def score(name, reference):
        return paired(losses, top, targets, name, reference)

    return dict(
        targets=targets.size,
        against_dense={k: score(k, "dense") for k in losses},
        against_own_draft={k: score(k, k + "_off") for k in ("middle", "last")},
    )


def validation_order(size, confirm=False):
    start = 1792 if confirm else 1664
    indices = np.random.default_rng(671).permutation(size)[start : start + 128]
    if len(indices) != 128:
        raise ValueError("Expected 128 separate validation rows")
    return indices


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    models, meta, report = load_trial(args)
    valid = read_rows(args.data, meta, "valid")
    indices = validation_order(len(valid), args.confirm)
    if args.confirm:
        report["confirmation"] = True
    report.update(validation_order=checksum(indices), **evaluate(models, valid[indices]))
    atomic_json(args.output, report)
    print(args.run, {k: round(v["delta_nll"], 7) for k, v in report["against_dense"].items()}, flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "run", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--confirm", action="store_true", help="Use the next 128 rows with no overlap")
    run(p.parse_args())
