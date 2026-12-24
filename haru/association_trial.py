"""Separate the effects of repetition, wording diversity and English retention."""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.association import AssociationHead, evidence, token_features
from haru.association_data import assignments
from haru.binding_data import SPLITS, encode_questions, encode_rows
from haru.profiles import load_profile
from haru.reasoning_io import load_base, load_sample
from haru.recall_trial import cache, drift, intervention_loss, natural, retrieval
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic

ARMS = {
    "no_counts": ("varied", False, True),
    "two_forms": ("practice", True, True),
    "six_forms": ("varied", True, True),
    "no_retention": ("varied", True, False),
}


class Features(NamedTuple):
    windows: torch.Tensor
    visible: torch.Tensor
    ids: torch.Tensor
    draft: torch.Tensor
    targets: torch.Tensor

    def take(self, index):
        return Features(*(t[index] for t in self))


def prepare(table, batch, *, right=3):
    return Features(*evidence(table, batch.ids, batch.last, right=right), batch.ids, batch.draft, batch.targets)


def read(head, features, repeats):
    if head is None:
        return features.draft
    return head(*features[:4], repeats=repeats)


def fit(batch, replay, repeats, protect, epochs=16):
    torch.manual_seed(731)
    head = AssociationHead(right=batch.windows.size(-1) - 7)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.01)
    order = torch.Generator().manual_seed(48)
    for _ in range(epochs):
        groups = torch.randperm(len(batch.ids) // 4, generator=order)
        for group in groups.split(8):
            rows = (4 * group[:, None] + torch.arange(4)).flatten()
            items = batch.take(rows)
            predictions = read(head, items, repeats)
            loss = intervention_loss(predictions, items.targets, paired=True)
            if protect:
                english = replay.take(torch.randint(len(replay.ids), (32,)))
                loss = loss + 4 * drift(read(head, english, repeats), english.draft)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    return head.eval()


@torch.no_grad()
def evaluate(head, sets, valid, repeats):
    report = {name: retrieval(read(head, batch, repeats), batch) for name, batch in sets.items()}
    logits = read(head, valid, repeats)
    report["english"] = dict(
        nll=float(F.cross_entropy(logits, valid.targets[:, 0])),
        kl=float(drift(logits, valid.draft)),
        changed=int((logits.argmax(-1) != valid.draft.argmax(-1)).sum()),
    )
    return report


def run(args):
    profile = load_profile("sora")
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    base.eval()
    meta = load_sample(profile, args.data, identity)
    args.output.mkdir(parents=True, exist_ok=False)
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    # Use a fixed training-only vocabulary table for both dense seeds.
    table = token_features(tok, train[:4096])
    sets = {}
    for name in (*SPLITS, "varied", "objects", "reversed", "interruption"):
        count = 96 if name in ("practice", "varied") else 48
        if name in SPLITS:
            rows = encode_questions(tok, name, count)
        else:
            rows = encode_rows(tok, assignments(name, count, seed=379 if name == "varied" else 871))
        sets[name] = prepare(table, cache(base, list(rows)))
    replay = prepare(table, natural(base, train[unused_rows(identity, len(train), 4472)[4216:]]))
    evaluation = prepare(table, natural(base, valid[np.random.default_rng(671).permutation(len(valid))[:512]]))
    size = sum(p.numel() for p in AssociationHead().parameters()) + sum(p.numel() for p in base.parameters())
    if size + table.numel() >= profile.parameter_limit:
        raise ValueError("The association experiment exceeds its model budget")
    report = dict(
        binding=binding,
        base_seed=identity["seed"],
        parameters=size,
        table_values=table.numel(),
        updates=192,
        practice_groups=96,
        evaluation_groups=48,
        english_targets=512,
        baseline=evaluate(None, sets, evaluation, False),
        arms={},
    )
    for arm, (split, repeats, protect) in ARMS.items():
        head = fit(sets[split], replay, repeats, protect)
        result = evaluate(head, sets, evaluation, repeats)
        report["arms"][arm] = result
        save_atomic(
            args.output / (arm + ".pt"), dict(binding=binding, head=head.state_dict(), table=table, repeats=repeats)
        )
        print(arm, {k: result[k]["complete"] for k in sets}, result["english"], flush=True)
    atomic_json(args.output / "association.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
