"""Count real targets and padded decoder positions without building a model."""

import argparse
import json
from pathlib import Path

import numpy as np

from haru.profiles import STORY_PROFILES, load_profile, verify_profile_data
from haru.runtime import atomic_json
from haru.story_batches import aligned_width
from haru.v4_pilot import read_rows, target_counts, verify_sample


def count(lengths, width, batch, micro, *, training):
    minimum = batch if training else 1
    if not 1 <= micro <= batch or len(lengths) < minimum or lengths.min() < 1 or lengths.max() > width:
        raise ValueError("Check the lengths, batch and microbatch")
    # The trainer consumes complete updates. Validation also evaluates the last partial group.
    used = len(lengths) // batch * batch if training else len(lengths)
    positions = 0
    if training:
        groups = np.sort(lengths[:used].reshape(-1, batch), axis=1)
        for start in range(0, batch, micro):
            end = min(start + micro, batch)
            maxima, counts = np.unique(groups[:, end - 1], return_counts=True)
            positions += (end - start) * sum(
                aligned_width(n, width) * int(k) for n, k in zip(maxima, counts, strict=True)
            )
    else:
        for start in range(0, used, micro):
            part = lengths[start : start + micro]
            positions += len(part) * aligned_width(part.max(), width)
    return dict(
        used_rows=used,
        unused_rows=len(lengths) - used,
        unused_targets=int(lengths[used:].sum()),
        targets=int(lengths[:used].sum()),
        fixed=used * width,
        trimmed=positions,
    )


def measure(profile, data, batch, micro, seed):
    meta = json.loads((data / "manifest.json").read_bytes())
    hashes = verify_sample(data, meta)
    verify_profile_data(load_profile(profile), meta, hashes)
    result = dict(profile=profile, hashes=hashes, batch=batch, micro=micro, seed=seed)
    for split in ("train", "valid"):
        rows = read_rows(data, meta, split)
        lengths = np.concatenate([target_counts(rows[i : i + 4096], 0) for i in range(0, len(rows), 4096)])
        if int(lengths.sum()) != meta[split]["tokens"]:
            raise ValueError("Target totals differ from the manifest")
        if split == "train":
            lengths = np.random.default_rng(seed).permutation(lengths)
        result[split] = count(lengths, meta["length"], batch, micro, training=split == "train")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=STORY_PROFILES, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--micro", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh output path")
    result = measure(args.profile, args.data, args.batch, args.micro, args.seed)
    atomic_json(args.output, result)
    print(result)
