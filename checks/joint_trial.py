"""Compare Korean-only and multilingual updates using one shared vocabulary on CPU."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from checks.scale_data import digest
from checks.scale_models import build
from checks.scale_trial import train
from haru.runtime import atomic_json

MIXES = {"ko": ("ko",) * 8, "ko-en": ("ko",) * 6 + ("en", "en"), "ko-en-ja": ("ko",) * 6 + ("en", "ja")}


def draw(rows, count, seed):
    rng = np.random.default_rng(seed)
    samples = []
    for idx in rng.permutation(len(rows)):
        row = rows[idx]
        length = int(np.count_nonzero(row))
        if length < 65:
            continue
        start = rng.integers(0, length - 64)
        samples.append(row[start : start + 65])
        if len(samples) == count:
            return torch.tensor(np.stack(samples), dtype=torch.long)
    raise ValueError("Not enough complete windows")


def experiment(root, output):
    output.mkdir(parents=True, exist_ok=False)
    meta = json.loads((root / "study.json").read_bytes())
    if digest(root / "tokenizer.json") != meta["sha256"]:
        raise ValueError("The joint tokenizer changed")

    def read(lang, split, count, seed):
        path = root / f"{lang}.{split}.bin"
        if digest(path) != meta["languages"][lang][split]["sha256"]:
            raise ValueError("Changed trial data")
        return draw(np.fromfile(path, dtype="<u2").reshape(-1, 257), count, seed)

    valid = {lang: read(lang, "valid", 24, 17) for lang in ("ko", "en", "ja")}
    for seed in (1337, 1338):
        sources = {lang: read(lang, "train", n, seed) for lang, n in (("ko", 256), ("en", 64), ("ja", 32))}
        for label, mix in MIXES.items():
            rows = torch.stack(
                [
                    sources[lang][mix[:i].count(lang) * 32 : (mix[:i].count(lang) + 1) * 32]
                    for i, lang in enumerate(mix)
                ],
                dim=1,
            )
            torch.manual_seed(seed)
            model = build("20m")
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                report = train(model, rows, valid)
            report.update(seed=seed, mixture=label, targets=32 * 8 * 64, vocabulary=meta["sha256"])
            atomic_json(output / f"{label}-{seed}.json", report)
            del model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    experiment(**vars(p.parse_args()))
