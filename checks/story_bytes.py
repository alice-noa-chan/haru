"""Compare the same Korean continuations across the two Haru vocabularies."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from checks.release_validation import selected, sha256
from haru.runtime import atomic_json
from haru.story_batches import trim_right
from haru.v4_pilot import read_rows, target_counts


def split_story(row, vocab):
    """ByteLevel represents one UTF-8 byte per vocabulary character."""
    ids = row[: np.count_nonzero(row)]
    if len(ids) < 3 or ids[-1] != 1 or np.any(ids[:-1] < 2):
        raise ValueError("Expected one right-padded story ending in EOS")
    pieces = [vocab[token] for token in ids[:-1]]
    # ByteLevel encodes an ordinary space as U+0120.
    text = "".join(pieces)
    prefix, space, rest = text.partition("\u0120")
    if not prefix or not space or not rest:
        raise ValueError("Missing prefix or continuation")
    offset = 0
    for count, piece in enumerate(pieces, start=1):
        offset += len(piece)
        if offset == len(prefix):
            return text, count, len(text) - offset
        if offset > len(prefix):
            break
    raise ValueError("The first space must start a token")


def aligned(rows, vocabs):
    starts = [[], []]
    sizes = []
    for pair in zip(*rows, strict=True):
        a, b = [split_story(row, vocab) for row, vocab in zip(pair, vocabs, strict=True)]
        if a[0] != b[0] or a[2] != b[2]:
            raise ValueError("The two packs contain different story bytes")
        starts[0].append(a[1])
        starts[1].append(b[1])
        sizes.append(a[2])
    if not sizes:
        raise ValueError("No matching stories")
    return starts, np.array(sizes)


@torch.inference_mode()
def losses(model, rows, starts, batch=64):
    """Score the first space and all later text. Exclude the prefix, EOS and padding."""
    device = model.embedding.weight.device
    values = []
    for i in range(0, len(rows), batch):
        group = rows[i : i + batch]
        chunk = trim_right(group, target_counts(group, 0))
        ids = torch.tensor(chunk, device=device, dtype=torch.long)
        labels = ids[:, 1:]
        first = torch.tensor(starts[i : i + batch], device=device)
        keep = (torch.arange(1, ids.shape[1], device=device) >= first[:, None]) & (labels > 1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(ids[:, :-1], positions=keep)
            loss = F.cross_entropy(logits, labels[keep], reduction="none")
        result = torch.zeros_like(labels, dtype=torch.float32)
        result[keep] = loss.float()
        values.append(result.sum(1, dtype=torch.float64).cpu())
    scores = torch.cat(values).numpy() / math.log(2)
    if not np.isfinite(scores).all() or not (scores > 0).all():
        raise ValueError("Invalid continuation scores")
    return scores


def compare(device):
    rows, vocabs, models = [], [], {}
    for name, source in (("haru", "haru-v4-screened"), ("haru_large", "haru-screened")):
        root = Path("runs") / source
        folder = Path("runs") / (name + "-main")
        model, meta, report = selected(name, root, folder)
        tok = json.loads((root / "tokenizer.json").read_bytes())
        if tok["decoder"]["type"] != "ByteLevel" or tok["model"]["type"] != "BPE":
            raise ValueError("Expected the original ByteLevel BPE vocabulary")
        vocabs.append({idx: piece for piece, idx in tok["model"]["vocab"].items()})
        rows.append(read_rows(root, meta, "valid")[report["validation_rows"] :])
        models[name] = (model, sha256(folder / "best.pt"))
    starts, sizes = aligned(rows, vocabs)
    result = dict(stories=len(sizes), continuation_bytes=int(sizes.sum()), device=device)
    totals = []
    for (name, (model, digest)), group, first in zip(models.items(), rows, starts, strict=True):
        bits = losses(model.to(device), group, first)
        totals.append(bits)
        result[name] = dict(checkpoint_sha256=digest, bits_per_byte=float(bits.sum() / sizes.sum()))
    result["lower_loss_stories"] = dict(
        haru=int((totals[0] < totals[1]).sum()), haru_large=int((totals[1] < totals[0]).sum())
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    result = compare(args.device)
    atomic_json(Path("runs/story-bytes.json"), result)
    print(result)
