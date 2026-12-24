"""Make a small Haru story pilot using the existing Korean document splits."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import numpy as np

from haru.profiles import load_profile
from haru.runtime import atomic_json
from haru.v4_data import fit


def stories(path, limit, seen):
    with path.open(encoding="utf-8") as source:
        for line in islice(source, limit):
            text = json.loads(line)["text"].strip()
            key = hashlib.sha256(" ".join(text.split()).encode()).digest()
            if text and key not in seen:
                seen.add(key)
                yield text


def story_rows(tokens, length, eos, pad):
    if length < 1 or pad == eos or pad in tokens:
        raise ValueError("Use a positive length and reserve the pad token for padding")
    ids = [*tokens, eos]
    for start in range(0, len(tokens), length):
        row = ids[start : start + length + 1]
        yield row + [pad] * (length + 1 - len(row))


def prepare(source, output, train_docs=8000, valid_docs=1000, length=128):
    profile = load_profile("haru")
    if min(train_docs, valid_docs, length) < 1 or length > profile.config.context:
        raise ValueError("Check sample size and context length")
    seen = set()
    valid = list(stories(source / "story.val.jsonl", valid_docs, seen))
    train = list(stories(source / "story.train.jsonl", train_docs, seen))
    if not train or not valid:
        raise ValueError("Need separate story training and validation documents")
    tokenizer = fit(train, profile.config.vocab)
    output.mkdir(parents=True, exist_ok=False)
    tokenizer.save(str(output / "tokenizer.json"))
    pad = tokenizer.token_to_id("<pad>")
    eos = tokenizer.token_to_id("<eos>")
    meta = dict(profile=profile.key, length=length, vocab=profile.config.vocab, pad_id=pad, sha256={})
    for split, documents in (("train", train), ("valid", valid)):
        count = targets = 0
        with (output / f"{split}.bin").open("wb") as stream:
            for start in range(0, len(documents), 256):
                for item in tokenizer.encode_batch(documents[start : start + 256]):
                    tokens = item.ids
                    targets += len(tokens)
                    for row in story_rows(tokens, length, eos, pad):
                        stream.write(np.asarray(row, dtype="<u2").tobytes())
                        count += 1
        if not count:
            raise ValueError("No full windows. Increase the sample size or lower the window length.")
        meta[split] = dict(documents=len(documents), windows=count, tokens=targets)
    for name in ["tokenizer.json", "train.bin", "valid.bin"]:
        with (output / name).open("rb") as f:
            meta["sha256"][name] = hashlib.file_digest(f, "sha256").hexdigest()
    atomic_json(output / "manifest.json", meta)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("packed/haru-v3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-docs", type=int, default=8000)
    p.add_argument("--valid-docs", type=int, default=1000)
    p.add_argument("--length", type=int, default=128)
    print(prepare(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
