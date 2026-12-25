"""Fit one local byte-level vocabulary and measure held-out costs in three languages."""

import argparse
import hashlib
import json
import unicodedata
from itertools import chain
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from checks.language_probe import TRIPLES, probe
from checks.screen_stories import CONTACT
from haru.runtime import atomic_json
from haru.v4_data import fit, windows

JA_HASH = {
    "train": "505d722e7fc560d9beddffebfe87c43a24d87616014927d9e8ff309033e50b93",
    "valid": "0f2f36e82da465fbbfee4d28ddb34f21677b45fdd0ccde6677a937eb2fcf06c2",
}


def source_documents(root, split):
    meta = json.loads((root / "manifest.json").read_bytes())
    for name in ("tokenizer.json", split + ".bin"):
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"][name]:
                raise ValueError("Source pack changed")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    rows = np.memmap(root / (split + ".bin"), dtype="<u2", mode="r").reshape(-1, meta["length"] + 1)
    if tok.token_to_id("<eos>") != 1 or tok.token_to_id("<pad>") != 0:
        raise ValueError("Unexpected boundaries")
    yield from reconstruct(rows, tok)


def reconstruct(rows, tok):
    doc = []
    for row in rows:
        ids = row[row != 0].tolist()
        if not ids or (doc and doc[-1] != ids[0]) or 1 in ids[:-1]:
            raise ValueError("Broken document continuation")
        doc.extend(ids[1:] if doc else ids)
        if doc[-1] == 1:
            yield tok.decode(doc[:-1])
            doc = []
    if doc:
        raise ValueError("Incomplete final document")


def japanese(root, split):
    raw = (root / ("val.txt" if split == "valid" else "train.txt")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != JA_HASH[split]:
        raise ValueError("Unexpected Japanese input")
    return raw.decode("utf-8-sig").splitlines()


def select(texts, seen, limit):
    output = []
    for text in texts:
        text = text.strip()
        if len(text) < 30 or CONTACT.search(text) or "<pad>" in text or "<eos>" in text:
            continue
        key = "".join(unicodedata.normalize("NFC", text).casefold().split())
        if key in seen:
            continue
        seen.add(key)
        output.append(text)
        if len(output) == limit:
            break
    if not output:
        raise ValueError("No usable documents")
    return output


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    ko = Path("runs/haru-gpu-pilot")
    en = Path("runs/sora-100m-sample")
    data = {}
    seen = {"".join(s.casefold().split()) for s in chain.from_iterable(TRIPLES)}
    for split in ("valid", "train"):
        data[split] = {
            "ko": select(source_documents(ko, split), seen, 8192),
            "en": select(source_documents(en, split), seen, 500),
            "ja": select(japanese(Path("runs/scale/ja"), split), seen, 4000),
        }
    tok = fit(chain.from_iterable(data["train"].values()), 16384)
    tok.save(str(output / "tokenizer.json"))
    original = Tokenizer.from_file(str(ko / "tokenizer.json"))
    report = dict(
        vocab=16384, sha256=hashlib.sha256((output / "tokenizer.json").read_bytes()).hexdigest(), languages={}
    )
    for i, lang in enumerate(("ko", "en", "ja")):
        valid = data["valid"][lang]
        parallel = [t[i] for t in TRIPLES]
        info = dict(parallel=probe(tok, parallel), heldout={})
        for label, codec in (("haru", original), ("joint", tok)):
            score = probe(codec, valid)
            score.pop("lengths")
            info["heldout"][label] = score
        for split in ("train", "valid"):
            texts = data[split][lang]
            path = output / f"{lang}.{split}.bin"
            count = targets = 0
            with path.open("xb") as f:
                for row in windows(tok, texts, 256, keep_endings=True):
                    count += 1
                    targets += np.count_nonzero(row[1:])
                    f.write(np.asarray(row, dtype="<u2").tobytes())
            info[split] = dict(
                documents=len(texts),
                windows=count,
                targets=int(targets),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        report["languages"][lang] = info
    atomic_json(output / "study.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(run(args.output))
