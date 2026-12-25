"""Copy complete screened stories into a separate local pack without changing tokenization."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from haru.runtime import atomic_json


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def copy_split(rows, destination, review, limit=None, *, vocab=16384):
    count = review["documents"]
    keep = np.ones(count, dtype=bool)
    excluded = review["excluded"]
    if excluded != sorted(set(excluded)) or any(type(i) is not int or not 0 <= i < count for i in excluded):
        raise ValueError("Invalid exclusion list")
    keep[excluded] = False
    if limit is not None:
        if not 0 < limit <= keep.sum():
            raise ValueError("Too few screened documents")
        keep[np.flatnonzero(keep)[limit:]] = False
    offset = windows = targets = 0
    with destination.open("xb") as out:
        for start in range(0, len(rows), 4096):
            block = rows[start : start + 4096]
            lengths = (block != 0).sum(1)
            if (
                (lengths < 2).any()
                or (block >= vocab).any()
                or not np.array_equal(block != 0, np.arange(block.shape[1]) < lengths[:, None])
            ):
                raise ValueError("Bad token or right padding")
            ends = block[np.arange(len(block)), lengths - 1] == 1
            if (block == 1).sum() != ends.sum():
                raise ValueError("Unexpected internal end token")
            ids = offset + np.cumsum(ends) - ends
            if ids[-1] >= count:
                raise ValueError("Unexpected document boundary")
            selected = keep[ids]
            block[selected].tofile(out)
            windows += int(selected.sum())
            targets += int((lengths[selected] - 1).sum())
            offset += int(ends.sum())
    if offset != count or not windows:
        raise ValueError("Incomplete document coverage")
    return dict(documents=int(keep.sum()), windows=windows, tokens=targets)


def prepare(root, screen, output, pilot):
    source = json.loads((root / "manifest.json").read_bytes())
    review = json.loads(screen.read_bytes())
    vocab = {"haru": 8192, "haru_large": 16384, "haru-100m": 16384}.get(source["profile"])
    if output.exists() or not vocab or source["vocab"] != vocab or not source["source"]["clean"]:
        raise ValueError("Use a fresh path and audited stories with the matching vocabulary")
    for name in ("tokenizer.json", "train.bin", "valid.bin"):
        if checksum(root / name) != source["sha256"][name]:
            raise ValueError("Changed input pack")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp) / "data"
        folder.mkdir()
        shutil.copyfile(root / "tokenizer.json", folder / "tokenizer.json")
        meta = {k: source[k] for k in ("profile", "length", "vocab", "pad_id", "balance_tails")}
        if meta["profile"] == "haru-100m":
            meta["profile"] = "haru_large"
        meta.update(screen_sha256=checksum(screen), pilot=pilot, parent_sha256=source["sha256"])
        for name, split, size in (("valid", "val", 512), ("train", "train", 8192)):
            info = review[split]
            if info["sha256"] != source["source"][split]["sha256"] or info["documents"] != source[name]["documents"]:
                raise ValueError("The screen and the packed document order differ")
            rows = np.memmap(root / f"{name}.bin", dtype="<u2", mode="r").reshape(-1, source["length"] + 1)
            meta[name] = copy_split(rows, folder / f"{name}.bin", info, size if pilot else None, vocab=vocab)
        meta["sha256"] = {name: checksum(folder / name) for name in ("tokenizer.json", "train.bin", "valid.bin")}
        atomic_json(folder / "manifest.json", meta)
        folder.rename(output)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/haru-v4-stories"))
    p.add_argument("--screen", type=Path, default=Path("runs/scale/screen.json"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--pilot", action="store_true")
    print(prepare(**vars(p.parse_args())))
