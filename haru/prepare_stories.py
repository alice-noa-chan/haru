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


def story_rows(tokens, length, eos, pad, *, balance_tails=False):
    """Use the last input token of each row as context for its next prediction."""
    if length < 1 or pad == eos or pad in tokens or eos in tokens:
        raise ValueError("Use a positive length and reserve the pad and EOS tokens")
    ids = [*tokens, eos]
    start = 0
    while start < len(tokens):
        remaining = len(tokens) - start
        size = min(remaining, length)
        # Split only the final two rows. A story of 129 tokens gets 65 and 64
        # targets instead of a full row followed by an isolated EOS prediction.
        if balance_tails and length < remaining < 2 * length:
            size = (remaining + 1) // 2
        row = ids[start : start + size + 1]
        yield row + [pad] * (length + 1 - len(row))
        start += size


def prepare(source, output, train_docs=8000, valid_docs=1000, length=128, balance_tails=False):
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
    if balance_tails:
        meta["balance_tails"] = True
    for split, documents in (("train", train), ("valid", valid)):
        count = targets = 0
        with (output / f"{split}.bin").open("wb") as stream:
            for start in range(0, len(documents), 256):
                for item in tokenizer.encode_batch(documents[start : start + 256]):
                    tokens = item.ids
                    targets += len(tokens)
                    for row in story_rows(tokens, length, eos, pad, balance_tails=balance_tails):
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
    p.add_argument("--balance-tails", action="store_true", help="Share the last two rows of a story evenly")
    print(prepare(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
