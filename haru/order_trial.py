"""Test word order and a source-confidence cutoff on new questions and English rows."""

import argparse
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from haru.architecture.association import evidence, token_features
from haru.association_data import assignments
from haru.association_trial import evaluate, fit, prepare
from haru.binding_data import encode_rows
from haru.profiles import load_profile
from haru.reasoning_io import load_base, load_sample
from haru.recall_trial import cache, natural
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic


@torch.no_grad()
def calibrate(head, table, ids):
    last = torch.full((len(ids),), ids.size(1) - 1)
    windows, visible = evidence(table, ids, last, right=6)
    confidence = head.weights(windows, visible).amax(1)
    return float(torch.quantile(confidence, 0.99, interpolation="higher"))


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    args.output.mkdir(parents=True, exist_ok=False)
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    table = token_features(tok, train[:4096])
    sets = {}
    for name in ("varied", "mixed", "objects", "reversed", "crossed", "interruption"):
        training = name in ("varied", "mixed")
        seed = 379 if training else (3197 if name == "crossed" else 871)
        rows = encode_rows(tok, assignments(name, 96 if training else 48, seed))
        sets[name] = prepare(table, cache(base, list(rows)), right=6)
    order = unused_rows(identity, len(train), 4984)
    replay = prepare(table, natural(base, train[order[4216:4472]]), right=6)
    calibration = torch.tensor(train[order[4472:], :48].astype("int64"))
    heldout = np.random.default_rng(671).permutation(len(valid))[512:1024]
    evaluation = prepare(table, natural(base, valid[heldout]), right=6)
    report = dict(
        binding=binding,
        base_seed=identity["seed"],
        practice_groups=96,
        evaluation_groups=48,
        updates=192,
        english_targets=512,
        calibration_prefixes=512,
        baseline=evaluate(None, sets, evaluation, True),
        arms={},
    )
    for split in ("varied", "mixed"):
        head = fit(sets[split], replay, True, True)
        threshold = calibrate(head, table, calibration)
        for name, cutoff in ((split, 0.0), (split + "_guarded", threshold)):
            head.threshold = cutoff
            result = evaluate(head, sets, evaluation, True)
            result["threshold"] = cutoff
            report["arms"][name] = result
            print(name, {k: result[k]["complete"] for k in sets}, result["english"], flush=True)
        save_atomic(
            args.output / (split + ".pt"),
            dict(binding=binding, head=head.state_dict(), table=table, threshold=threshold),
        )
    atomic_json(args.output / "order.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
