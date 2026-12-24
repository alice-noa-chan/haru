"""Separate improvements at block seven from changes in the final decoder."""

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.auxiliary import ARMS, early_logits, forward_states
from haru.aux_train import inputs, load_arm, parser
from haru.joint_eval import load_arm as load_control
from haru.joint_eval import paired
from haru.mix_trial import checksum
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


def load_models(args):
    base, meta, _, record = inputs(args)
    control = load_control(args.control / "dense.pt", record, "dense", base)
    settings = record["settings"]
    models = {"dense": control}
    training = {}
    for arm in ARMS:
        models[arm] = load_arm(args, settings, arm, base)
        training[arm] = digest(args.output / arm / "train.json")
    return models, meta, dict(settings=settings, control=digest(args.control / "train.json"), training=training)


def validation(size):
    rows = np.random.default_rng(671).permutation(size)[7808:7936]
    if len(rows) != 128:
        raise ValueError("Need 128 separate validation rows")
    return np.split(rows, 2)


@torch.inference_mode()
def evaluate(models, windows):
    target = windows[:, 1:].numpy()
    losses, top = {}, {}
    for rows in windows.split(2):

        def record(key, logits):
            scores = F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten(), reduction="none")
            losses.setdefault(key, []).append(scores.view_as(rows[:, 1:]).double().numpy())
            top.setdefault(key, []).append(logits.argmax(-1).numpy())

        for name, base in models.items():
            final, early = forward_states(base, rows[:, :-1])
            record(name, F.linear(base.norm(final), base.embedding.weight))
            record(name + "_seven", early_logits(base, early))
            if name == "revisit":
                final, early = forward_states(base, rows[:, :-1], revisit=True, inject=True)
                record("injected", F.linear(base.norm(final), base.embedding.weight))
                record("refined_seven", early_logits(base, early))
    losses = {k: np.concatenate(v) for k, v in losses.items()}
    top = {k: np.concatenate(v) for k, v in top.items()}
    if not all(np.isfinite(x).all() for x in losses.values()):
        raise ValueError("Nonfinite auxiliary evaluation")

    def score(key, reference):
        return paired(losses, top, target, key, reference)

    return dict(
        targets=target.size,
        final={k: score(k, "dense") for k in (*models, "injected")},
        block_seven={k: score(k + "_seven", "dense_seven") for k in (*models, "refined")},
        revisit_vs_early=score("revisit", "early"),
        injected_vs_revisit=score("injected", "revisit"),
        refined_vs_first=score("refined_seven", "revisit_seven"),
    )


def run(args):
    path = args.output / "english.json"
    if path.exists():
        raise FileExistsError(path)
    models, meta, report = load_models(args)
    rows = read_rows(args.data, meta, "valid")
    report["evaluation"] = {}
    for name, sample in zip(("first", "repeat"), validation(len(rows)), strict=True):
        result = evaluate(models, torch.tensor(rows[sample], dtype=torch.long))
        report["evaluation"][name] = dict(rows=checksum(sample), **result)
        print(name, {k: round(v["delta_nll"], 6) for k, v in result["final"].items()}, flush=True)
    atomic_json(path, report)


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
