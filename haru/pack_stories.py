"""Pack audited Korean documents with a frozen pilot tokenizer in bounded batches."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

from haru.profiles import STORY_PROFILES, load_profile, verify_profile_data
from haru.runtime import atomic_json
from haru.v4_data import padded_rows
from haru.v4_pilot import verify_sample


def unique_records(path, info, index):
    checksum = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        for line in stream:
            checksum.update(line)
            count += 1
            text = json.loads(line)["text"].strip()
            key = hashlib.sha256(" ".join(text.split()).encode()).digest()
            if index.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount:
                yield text
    if checksum.hexdigest() != info["sha256"] or count != info["documents"]:
        raise ValueError(f"Story source changed after the audit: {path.name}")


def write_rows(path, records, tokenizer, length):
    eos = tokenizer.token_to_id("<eos>")
    pad = tokenizer.token_to_id("<pad>")
    if pad != 0 or eos is None or eos == pad:
        raise ValueError("Keep pad at zero and use a separate EOS token")
    documents = windows = targets = 0
    with path.open("xb") as stream:
        while batch := list(islice(records, 256)):
            rows = []
            for item in tokenizer.encode_batch(batch):
                tokens = item.ids
                if not tokens:
                    raise ValueError("Cannot pack an empty story")
                documents += 1
                targets += len(tokens)
                rows.extend(padded_rows(tokens, length, eos, pad, balance_tails=True))
            windows += len(rows)
            stream.write(np.asarray(rows, dtype="<u2").tobytes())
    if not documents:
        raise ValueError("Each split needs unique stories")
    return dict(documents=documents, windows=windows, tokens=targets)


def pack(source, pilot, audit, output, profile, length):
    if output.exists():
        raise FileExistsError(output)
    if profile not in STORY_PROFILES:
        raise ValueError("Use a Korean story profile")
    product = load_profile(profile)
    if not 1 <= length <= product.config.context:
        raise ValueError("Check the context length")
    report = json.loads(audit.read_bytes())
    if report.get("clean") is not True:
        raise ValueError("Resolve the source audit findings before packing")
    sample = json.loads((pilot / "manifest.json").read_bytes())
    verify_profile_data(product, sample, verify_sample(pilot, sample))
    vocab = product.config.vocab
    meta = dict(profile=product.key, length=length, vocab=vocab, pad_id=0, balance_tails=True, source=report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        root = Path(temporary)
        packed = root / "packed"
        packed.mkdir()
        raw = (pilot / "tokenizer.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != sample["sha256"]["tokenizer.json"]:
            raise ValueError("Pilot tokenizer changed during preparation")
        tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        if tokenizer.get_vocab_size() != vocab or vocab > 65536:
            raise ValueError("Check tokenizer size and the 16-bit token format")
        (packed / "tokenizer.json").write_bytes(raw)
        with closing(sqlite3.connect(root / "index.db")) as index:
            index.execute("PRAGMA cache_size = -65536")
            index.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
            for split, name in (("val", "valid"), ("train", "train")):
                records = unique_records(source / f"story.{split}.jsonl", report[split], index)
                meta[name] = write_rows(packed / f"{name}.bin", records, tokenizer, length)
                meta[name]["duplicates_removed"] = report[split]["documents"] - meta[name]["documents"]
                index.commit()
        meta["sha256"] = verify_sample(packed, {})
        atomic_json(packed / "manifest.json", meta)
        packed.rename(output)
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("packed/haru-v3"))
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--audit", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile", choices=STORY_PROFILES, required=True)
    p.add_argument("--length", type=int, required=True)
    print(pack(**vars(p.parse_args())))
