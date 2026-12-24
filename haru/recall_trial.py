"""Test whether structured retrieval practice transfers to changed English facts."""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.reasoning import EFFORTS
from haru.architecture.recall import RecallHead, dense_features, last_logits
from haru.binding_data import SPLITS, encode_questions
from haru.profiles import load_profile
from haru.reasoning_io import load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic

# Compare one change at a time. All heads see the same practice batches.
ARMS = {
    "content": (False, False, False),
    "links": (True, False, False),
    "paired": (True, True, False),
    "protected": (True, True, True),
}


class Cache(NamedTuple):
    hidden: torch.Tensor
    ids: torch.Tensor
    last: torch.Tensor
    draft: torch.Tensor
    targets: torch.Tensor

    def take(self, indices):
        return Cache(*(x[indices] for x in self))


@torch.no_grad()
def cache(base, rows):
    prompts, targets = zip(*rows, strict=True)
    last = torch.tensor([len(seq) - 1 for seq in prompts])
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(seq) for seq in prompts], batch_first=True)
    states = torch.cat([dense_features(base, part) for part in ids.split(32)])
    return Cache(states, ids, last, last_logits(base, states, last), torch.tensor(targets))


def natural(base, rows):
    # One fixed target per document window. Never include it in the prefix.
    return cache(base, [(row[:48].tolist(), [int(row[48])]) for row in rows])


def predict(head, batch, linked, effort):
    return head(batch.hidden, batch.ids, batch.last, batch.draft, linked=linked, effort=effort)


def intervention_loss(logits, targets, paired):
    ce = F.cross_entropy(logits, targets[:, 0])
    if not paired:
        return ce
    margin = logits.gather(1, targets)
    return F.softplus(0.5 + margin[:, 1] - margin[:, 0]).mean() + 0.1 * ce


def drift(logits, draft):
    return F.kl_div(logits.log_softmax(-1), draft.softmax(-1), reduction="batchmean")


def fit(practice, replay, arm, cycles=8):
    linked, paired, protect = ARMS[arm]
    torch.manual_seed(157)
    head = RecallHead(practice.hidden.size(-1))
    optimizer = torch.optim.AdamW(
        [
            dict(params=[p for name, p in head.named_parameters() if name != "links.weight"], lr=0.002),
            dict(params=head.links.parameters(), lr=0.05),
        ]
    )
    generator = torch.Generator().manual_seed(587)
    efforts = [key for key in EFFORTS if key != "none"]
    for _ in range(cycles):
        groups = torch.randperm(len(practice.ids) // 4, generator=generator)
        for step, indices in enumerate(groups.split(8)):
            rows = (indices[:, None] * 4 + torch.arange(4)).flatten()
            batch = practice.take(rows)
            effort = efforts[step % len(efforts)]
            logits = predict(head, batch, linked, effort)
            loss = intervention_loss(logits, batch.targets, paired)
            if protect:
                ordinary = replay.take(torch.randint(len(replay.ids), (16,)))
                loss = loss + 4 * drift(predict(head, ordinary, linked, effort), ordinary.draft)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
    return head.eval()


def retrieval(logits, batch):
    def right(scores):
        chosen = scores.gather(1, batch.targets)
        return chosen[:, 0] > chosen[:, 1]

    correct = right(logits)
    draft = right(batch.draft)
    grouped = correct.view(-1, 4)
    return dict(
        correct=int(correct.sum()),
        first=int(grouped[:, ::2].sum()),
        second=int(grouped[:, 1::2].sum()),
        complete=int(grouped.all(1).sum()),
        fixes=int((correct & ~draft).sum()),
        regressions=int((draft & ~correct).sum()),
        top1=int((logits.argmax(-1) == batch.targets[:, 0]).sum()),
    )


@torch.no_grad()
def measure(head, linked, effort, sets, valid):
    result = {}
    for name, batch in sets.items():
        logits = predict(head, batch, linked, effort)
        result[name] = retrieval(logits, batch)
    logits = predict(head, valid, linked, effort)
    result["english"] = dict(
        nll=float(F.cross_entropy(logits, valid.targets[:, 0])),
        kl=float(drift(logits, valid.draft)),
        changed=int((logits.argmax(-1) != valid.draft.argmax(-1)).sum()),
    )
    return result


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    base.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    sets = {name: cache(base, list(encode_questions(tok, name, 96 if name == "practice" else 48))) for name in SPLITS}
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    replay = natural(base, train[unused_rows(identity, len(train), 4472)[4216:]])
    evaluation = natural(base, valid[np.random.default_rng(671).permutation(len(valid))[:512]])
    initial = RecallHead(base.cfg.width)
    count = sum(p.numel() for p in initial.parameters()) + sum(p.numel() for p in base.parameters())
    if count >= profile.parameter_limit:
        raise ValueError("Recall weights exceed the model budget")
    report = dict(
        binding=binding,
        base_seed=identity["seed"],
        parameters=count,
        practice_groups=96,
        evaluation_groups=48,
        english_targets=512,
        updates=96,
        baseline=measure(initial, False, "none", sets, evaluation),
        arms={},
    )
    for arm, (linked, _, _) in ARMS.items():
        head = fit(sets["practice"], replay, arm)
        results = {effort: measure(head, linked, effort, sets, evaluation) for effort in EFFORTS if effort != "none"}
        report["arms"][arm] = results
        save_atomic(args.output / (arm + ".pt"), dict(binding=binding, head=head.state_dict(), linked=linked))
        print(arm, {key: results["medium"][key]["complete"] for key in sets}, results["medium"]["english"], flush=True)
    atomic_json(args.output / "recall.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
