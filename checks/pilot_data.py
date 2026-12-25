"""Check the token files and compare validation windows with training windows."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from haru.profiles import PILOTS, load_profile, verify_profile_data
from haru.v4_pilot import read_rows, target_counts, verify_sample


def check_story_rows(rows, start, counts, eos, balance_tails):
    """A row without EOS must continue with the same boundary token in the next row."""
    width = rows.shape[1] - 1
    for offset, count in enumerate(counts):
        pos = start + offset
        row = rows[pos]
        if eos in row[:count]:
            raise ValueError(f"Unexpected EOS inside story row {pos}")
        if row[count] == eos:
            continue
        if pos + 1 == len(rows) or rows[pos + 1, 0] != row[count]:
            raise ValueError(f"Missing story continuation after row {pos}")
        if count < width:
            if not balance_tails:
                raise ValueError("A padded story must end with EOS")
            following = rows[pos + 1]
            size = np.count_nonzero(following[1:])
            if count + size <= width or count - size not in (0, 1) or following[size] != eos:
                raise ValueError(f"Invalid balanced ending at row {pos}")


def scan(rows, vocab, pad, eos, *, validation, index, balance_tails=False):
    """Keep only validation rows in memory. Each key includes the first input token."""
    tokens = endings = repeated = matches = matched_targets = 0
    longest_match = 0
    shortest = rows.shape[1] - 1
    for start in range(0, len(rows), 4096):
        block = rows[start : start + 4096]
        if block.max() >= vocab:
            raise ValueError(f"Token outside the vocabulary in the block starting at row {start}")
        counts = target_counts(block, pad)
        if pad != -100:
            expected = np.arange(block.shape[1]) <= counts[:, None]
            if not np.array_equal(block != pad, expected):
                raise ValueError(f"Invalid right padding in the block starting at row {start}")
            check_story_rows(rows, start, counts, eos, balance_tails)
        tokens += int(counts.sum())
        shortest = min(shortest, int(counts.min()))
        endings += int((block[:, 1:] == eos).sum())
        for row, count in zip(block, counts, strict=True):
            key = row.tobytes()
            if validation:
                repeated += int(key in index)
                index[key] += 1
            elif key in index:
                # Count each matching validation row once even if training repeats it.
                copies = index.pop(key)
                matches += copies
                matched_targets += copies * int(count)
                longest_match = max(longest_match, int(count))
    stats = dict(windows=len(rows), targets=tokens, shortest=shortest, eos=endings)
    if validation:
        stats["repeated_rows"] = repeated
    else:
        stats["matched_validation_rows"] = matches
        stats["matched_validation_targets"] = matched_targets
        stats["longest_match"] = longest_match
    return stats


def check(profile, root):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    hashes = verify_sample(root, meta)
    verify_profile_data(profile, meta, hashes)
    tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
    vocab = tokenizer.get_vocab_size()
    if vocab != meta["vocab"] or vocab != profile.config.vocab or not 1 <= meta["length"] <= profile.config.context:
        raise ValueError("Check the vocabulary size and the context length")
    pad = meta.get("pad_id", -100)
    eos = tokenizer.token_to_id("<eos>")
    if (profile.key == "haru" and pad != 0) or (profile.key == "sora" and pad != -100):
        raise ValueError("The padding rule does not match the profile")
    if tokenizer.token_to_id("<pad>") != 0 or eos is None or eos == 0:
        raise ValueError("The tokenizer needs <pad> at zero and a separate <eos> token")
    report = dict(profile=profile.key, hashes=hashes, length=meta["length"], vocab=vocab)
    index = Counter()
    for split in ("valid", "train"):
        rows = read_rows(root, meta, split)
        stats = scan(
            rows,
            vocab,
            pad,
            eos,
            validation=split == "valid",
            index=index,
            balance_tails=meta.get("balance_tails", False),
        )
        if stats["targets"] != meta[split]["tokens"]:
            raise ValueError(f"Wrong target count in the {split} manifest")
        if pad != -100 and stats["eos"] != meta[split]["documents"]:
            raise ValueError(f"Expected one EOS per story in {split}")
        report[split] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, choices=PILOTS)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    report = check(load_profile(args.profile), args.data)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
