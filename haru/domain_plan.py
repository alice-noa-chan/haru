"""Select unused, nonrepeating rows for matched topic and curriculum trials."""

import argparse
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from haru.mix_trial import classify
from haru.profiles import load_profile
from haru.reasoning_io import load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows

TOPICS = ("science", "procedure")


def select_topics(rows, indices, tokenizer, count):
    pools = {k: [] for k in TOPICS}
    for i in range(0, len(indices), 256):
        ids = indices[i : i + 256]
        for idx, text in zip(ids, tokenizer.decode_batch(rows[ids].tolist()), strict=True):
            label = classify(text)
            if label in pools and len(pools[label]) < count:
                pools[label].append(int(idx))
        if all(len(v) == count for v in pools.values()):
            return pools
    raise ValueError("Not enough rows in both topic pools")


def plans(common, pools):
    n = len(pools["science"])
    size = len(common)
    all_ids = [*common, *pools["science"], *pools["procedure"]]
    if n < 2 or n % 2 or n != len(pools["procedure"]) or size <= n or len(set(all_ids)) != len(all_ids):
        raise ValueError("Use equal even pools disjoint from the common rows")
    positions = np.random.default_rng(738).choice(np.arange(1, size), n, replace=False)
    positions.sort()
    mixed = [v for pair in zip(pools["science"][: n // 2], pools["procedure"][: n // 2], strict=True) for v in pair]
    orders = {"uniform": list(common)}
    for key, replacements in {**pools, "mixed": mixed}.items():
        order = list(common)
        for i, replacement in zip(positions, replacements, strict=True):
            order[i] = replacement
        orders[key] = order
    removed = set(positions)
    orders["late"] = [v for i, v in enumerate(common) if i not in removed] + mixed
    return orders


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    profile = load_profile("sora")
    _, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    train, valid = (read_rows(args.data, meta, k) for k in ("train", "valid"))
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    remaining = len(train) - identity["updates"] * identity["batch"]
    pool = unused_rows(identity, len(train), remaining)[5720:]
    common = pool[:2048].tolist()
    training = plans(common, select_topics(train, pool[2048:], tok, 384))
    shuffled = np.random.default_rng(671).permutation(len(valid))
    validation = dict(random=shuffled[2560:2688].tolist(), **select_topics(valid, shuffled[2688:], tok, 64))
    atomic_json(args.output, dict(binding=binding, seed=identity["seed"], orders=training, validation=validation))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
