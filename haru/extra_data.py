"""Combine only the new Sora windows and prove exact separation from the pilot."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from haru.education_data import FINEWEB, prior_windows
from haru.mix_trial import checksum
from haru.profiles import SORA_PILOT, load_profile, verify_profile_data
from haru.reasoning_io import digest
from haru.recent_data import LENGTH, SNAPSHOT
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, verify_sample


def write_split(path, sources, seen, vocab, seed):
    sizes = [len(rows) for rows in sources]
    if not all(sizes):
        raise ValueError("Both sources must contribute windows")
    order = np.random.default_rng(seed).permutation(sum(sizes))
    boundary = sizes[0]
    with path.open("xb") as stream:
        for chunk in np.array_split(order, (len(order) + 1023) // 1024):
            first = chunk < boundary
            block = np.empty((len(chunk), LENGTH + 1), dtype="<u2")
            block[first] = sources[0][chunk[first]]
            block[~first] = sources[1][chunk[~first] - boundary]
            if block.max() >= vocab or (block == 0).any():
                raise ValueError("Invalid token or padding in a complete Sora window")
            for row in block:
                key = hashlib.sha256(row).digest()
                if key in seen:
                    raise ValueError("A window repeats within or across samples")
                seen.add(key)
            block.tofile(stream)
    return dict(
        windows=len(order),
        tokens=LENGTH * len(order),
        source_windows=dict(education=sizes[0], june=sizes[1]),
        seed=seed,
        order=checksum(order),
    )


def run(args):
    old = json.loads((args.pilot / "manifest.json").read_bytes())
    if verify_sample(args.pilot, old) != SORA_PILOT:
        raise ValueError("Need the verified pilot files")
    roots = (args.education, args.recent)
    records = []
    for root, source in zip(roots, (FINEWEB, SNAPSHOT), strict=True):
        meta = json.loads((root / "manifest.json").read_bytes())
        hashes = verify_sample(root, meta)
        verify_profile_data(load_profile("sora"), meta, hashes)
        if (
            meta["source_sha256"] != source
            or hashes["tokenizer.json"] != SORA_PILOT["tokenizer.json"]
            or meta["length"] != LENGTH
            or meta["vocab"] != 8192
        ):
            raise ValueError("Check source identity, tokenizer, vocabulary and length")
        records.append(meta)
    prior = [digest(p / "manifest.json") for p in (args.pilot, args.recent)]
    if records[0]["prior_samples"] != prior:
        raise ValueError("Education data references different input samples")
    seen = set()
    prior_windows(args.pilot, seen)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        profile="sora",
        vocab=8192,
        length=LENGTH,
        excluded_pilot=prior[0],
        sources=[digest(p / "manifest.json") for p in roots],
    )
    for split, seed in (("valid", 671), ("train", 672)):
        rows = [read_rows(p, m, split) for p, m in zip(roots, records, strict=True)]
        manifest[split] = write_split(args.output / f"{split}.bin", rows, seen, 8192, seed)
        print(split, manifest[split], flush=True)
    shutil.copyfile(args.pilot / "tokenizer.json", args.output / "tokenizer.json")
    manifest["sha256"] = {name: digest(args.output / name) for name in SORA_PILOT}
    atomic_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "education", "recent", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(p.parse_args())
