"""Prepare one verified English snapshot with the existing Sora tokenizer."""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from tokenizers import Tokenizer

from haru.profiles import SORA_PILOT
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_corpus import Filter, PromptIndex

LENGTH = 256
SNAPSHOT = "05ac5b7a3130c901b4deda4c97ffd776808855a32bbf67e37cfbf3860844da20"


def host_split(url):
    address = urlsplit(url)
    if address.scheme not in ("http", "https") or not address.hostname:
        raise ValueError("Expected a web URL with a host")
    host = address.hostname.rstrip(".").removeprefix("www.")
    split = "valid" if hashlib.sha256(host.encode()).digest()[0] < 10 else "train"
    return host, split


def recent_records(rows):
    for row in rows:
        if (
            row["lang"] != "en"
            or not row["crawl_date"].startswith("2026-06-")
            or not 0.9 <= row["quality_score"] <= 1
            or not 0.9 <= row["language_score"] <= 1
        ):
            raise ValueError("Unexpected source date, language or quality score")
        yield row


def write_windows(rows, tok, guard, output, *, window_hashes=None):
    counts = {name: Counter() for name in ("train", "valid")}
    hosts = {name: set() for name in counts}
    first_rows = []
    if window_hashes is None:
        window_hashes = set()
    skipped = Counter()
    eos, pad = tok.token_to_id("<eos>"), tok.token_to_id("<pad>")
    if eos is None or pad is None:
        raise ValueError("Need the Sora special tokens")
    with (output / "train.bin").open("wb") as train, (output / "valid.bin").open("wb") as valid:
        for row in rows:
            text = row["text"].strip()
            host, split = host_split(row["url"])
            if not guard.accept(text):
                continue
            tokens = tok.encode(text).ids
            if eos in tokens or pad in tokens:
                skipped["embedded_special_token"] += 1
                continue
            tokens.append(eos)
            before = counts[split]["windows"]
            for start in range(0, len(tokens) - LENGTH, LENGTH):
                window = np.asarray(tokens[start : start + LENGTH + 1], dtype="<u2").tobytes()
                key = hashlib.sha256(window).digest()
                if key in window_hashes:
                    skipped["duplicate_window"] += 1
                    continue
                window_hashes.add(key)
                (valid if split == "valid" else train).write(window)
                counts[split]["windows"] += 1
            if counts[split]["windows"] == before:
                skipped["no_new_window"] += 1
                continue
            if split == "valid" and host not in hosts[split]:
                first_rows.append(before)
            hosts[split].add(host)
            counts[split]["documents"] += 1
    if hosts["train"] & hosts["valid"] or not all(hosts.values()):
        raise ValueError("Need two nonempty host-disjoint splits")
    result = {}
    for split, stats in counts.items():
        result[split] = dict(stats, hosts=len(hosts[split]), tokens=LENGTH * stats["windows"])
    return dict(**result, first_valid_rows=first_rows, skipped=dict(skipped), filter_counts=dict(guard.stats))


def prepare(source, tokenizer, exclude, output):
    if digest(source) != SNAPSHOT or digest(tokenizer) != SORA_PILOT["tokenizer.json"]:
        raise ValueError("Use the pinned English snapshot and Sora tokenizer")
    index = PromptIndex.load(exclude)
    tok = Tokenizer.from_file(str(tokenizer))
    output.mkdir(parents=True, exist_ok=False)
    with source.open(encoding="utf8") as stream:
        stats = write_windows(recent_records(json.loads(line) for line in stream), tok, Filter(index), output)
    shutil.copyfile(tokenizer, output / "tokenizer.json")
    hashes = {name: digest(output / name) for name in SORA_PILOT}
    manifest = dict(
        **stats,
        profile="sora",
        length=LENGTH,
        vocab=tok.get_vocab_size(),
        source_sha256=SNAPSHOT,
        reference_rows=dict(index.counts),
        sha256=hashes,
    )
    atomic_json(output / "manifest.json", manifest)
    print(manifest["train"], manifest["valid"], manifest["skipped"])
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "tokenizer", "exclude", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    prepare(args.source, args.tokenizer, args.exclude, args.output)
