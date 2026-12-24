"""Compare a small domain-enriched replay with uniform Sora replay."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.profiles import load_profile
from haru.reasoning_io import load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_corpus import words
from haru.v4_pilot import read_rows, save_atomic

SCIENCE = set(
    "energy earth species plant animal temperature heat pressure force air gas metal carbon chemical science material light mass water oxygen system cell food electric solar atoms".split()
)
PROCEDURE = set(
    "step steps first next then finally until before after using add remove place put turn cut use mix clean dry fill cover pour gently press pull".split()
)


def classify(text):
    tokens = set(words(text))
    science = len(tokens & SCIENCE)
    procedure = len(tokens & PROCEDURE)
    if science >= 3 and science >= procedure:
        return "science"
    if procedure >= 3:
        return "procedure"
    return "other"


def select(rows, order, tok, count):
    # Reserve an independent random slice before selecting the two proxy groups.
    groups = {"random": order[:count].tolist(), "science": [], "procedure": []}
    for start in range(count, len(order), 128):
        ids = order[start : start + 128]
        for idx, text in zip(ids, tok.decode_batch(rows[ids].tolist()), strict=True):
            name = classify(text)
            if name in groups and len(groups[name]) < count:
                groups[name].append(int(idx))
        if all(len(group) == count for group in groups.values()):
            return groups
    raise ValueError("Insufficient distinct samples for the selected groups")


def training_orders(groups):
    common, science, procedure = (groups[key] for key in ("random", "science", "procedure"))
    if (
        len(common) != len(science)
        or len(common) != len(procedure)
        or not len(common)
        or len(common) % 4
        or len({*common, *science, *procedure}) != 3 * len(common)
    ):
        raise ValueError("Use equal disjoint groups with a multiple of four rows")
    enriched = common.copy()
    enriched[1::4] = science[: len(common) // 4]
    enriched[3::4] = procedure[: len(common) // 4]
    return {"uniform": common, "enriched": enriched}


def loss(model, rows):
    batch = torch.tensor(rows.astype(np.int64))
    scores = model(batch[:, :-1])
    return F.cross_entropy(scores.flatten(0, 1), batch[:, 1:].flatten(), reduction="none").view(len(rows), -1).mean(1)


@torch.no_grad()
def evaluate(model, valid, groups):
    model.eval()
    results = {}
    for key, indices in groups.items():
        results[key] = torch.cat([loss(model, valid[indices[i : i + 4]]) for i in range(0, len(indices), 4)]).tolist()
    return results


def compare(before, after):
    results = {}
    for name, reference in before.items():
        values = np.asarray(after[name])
        delta = values - reference
        results[name] = dict(
            nll=float(values.mean()),
            delta=float(delta.mean()),
            better=int((delta < 0).sum()),
            paired_se=float(delta.std(ddof=1) / np.sqrt(len(delta))),
        )
    return results


def checksum(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def run(args):
    profile = load_profile("sora")
    model, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    # Do not reuse any of the first 120 review windows.
    pool = unused_rows(identity, len(train), 4216)[120:]
    training = training_orders(select(train, pool, tok, 96))
    validation = select(valid, np.random.default_rng(219).permutation(len(valid)), tok, 32)
    args.output.mkdir(parents=True, exist_ok=False)
    before = evaluate(model, valid, validation)
    report = dict(
        binding=binding,
        seed=identity["seed"],
        updates=48,
        batch=2,
        tokens=96 * meta["length"],
        validation={
            key: dict(rows=len(ids), sha256=checksum(ids), nll=float(np.mean(before[key])))
            for key, ids in validation.items()
        },
        arms={},
    )
    original = {key: value.clone() for key, value in model.blocks[-2:].state_dict().items()}
    tail = model.blocks[-2:]
    tail.requires_grad_(True)
    for arm, order in training.items():
        tail.load_state_dict(original)
        optimizer = torch.optim.AdamW(tail.parameters(), lr=0.00008, betas=(0.9, 0.95))
        model.train()
        for i in range(0, len(order), 2):
            optimizer.zero_grad(set_to_none=True)
            value = loss(model, train[order[i : i + 2]]).mean()
            value.backward()
            torch.nn.utils.clip_grad_norm_(tail.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        after = evaluate(model, valid, validation)
        report["arms"][arm] = dict(order=checksum(order), results=compare(before, after))
        if arm == "uniform":
            uniform = after
        save_atomic(args.output / (arm + ".pt"), dict(binding=binding, tail=tail.state_dict()))
        print(arm, report["arms"][arm], flush=True)
    report["enriched_vs_uniform"] = compare(uniform, after)
    atomic_json(args.output / "mix.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
