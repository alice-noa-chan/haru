"""Freeze equal-length Korean next-token examples for the decoder study."""

import argparse
import hashlib
import json
import random
import re
from itertools import islice
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.runtime import atomic_json

TOKENIZER = Path("runs/haru-100m-stories/tokenizer.json")
VOCAB_HASH = "2b2decf4f18f6338ad7cbe6206857de52666c852d8f0727a7a2a8ff6556c4d72"
SOURCES = ("story", "textbooks", "rules")
MIXES = {"story": (0, 0, 0, 0), "books": (0, 0, 0, 1), "mixed": (0, 0, 2, 1)}
PROMPTS = (
    "안개 때문에 강 건너 친구가 깃발을 볼 수 없었어요. 배도 없고 소리도 낼 수 없었어요. 두 친구가 약속한 신호를 보내려고",
    "정원에 물을 주고 싶은데 물뿌리개가 깨졌어요. 줄과 빈 병을 보던 아이는",
    "눈으로 만든 작은 집이 햇빛에 녹기 시작했어요. 전기를 쓰지 않고 집을 지키려고",
    "둘이서 그림책 한 권을 서로 다른 방에서 동시에 보고 싶었어요. 책을 찢지 않으려고",
)
# Reject obvious contact details and identifiers before any sample leaves the machine.
CONTACT = re.compile(r"@|https?://|www\.|(?:\d[\s().+-]*){7}|주소지|주민등록|계좌번호|전화번호", re.I)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample(path, tokenizer, count, rng, seen, skip=0):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in islice(stream, skip, None):
            text = json.loads(line)["text"]
            if CONTACT.search(text) or any(prompt in text for prompt in PROMPTS):
                continue
            ids = tokenizer.encode(text).ids
            if len(ids) < 64 or min(ids) < 2:
                continue
            ids.append(1)
            start = rng.randrange(len(ids) - 64)
            row = tuple(ids[start : start + 65])
            if row in seen:
                continue
            seen.add(row)
            rows.append(row)
            if len(rows) == count:
                return rows
    raise ValueError(f"Too few eligible examples in {path}")


def prepare(output, steps, seed):
    if steps < 2 or digest(TOKENIZER) != VOCAB_HASH:
        raise ValueError("Check the step count and the frozen vocabulary")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    if [tokenizer.token_to_id(s) for s in ("<pad>", "<eos>")] != [0, 1]:
        raise ValueError("Unexpected special tokens")
    seen = set()
    data = {}
    for split in ("val", "train"):
        for i, name in enumerate(SOURCES):
            root = Path("runs/rule-candidates" if name == "rules" else "packed/haru-v3")
            path = root / f"{name}.{split}.jsonl"
            count = 24 if split == "val" else steps * (4 if i == 0 else 1)
            skip = 0 if split == "val" else 8000 + seed % 10 * 2000
            rng = random.Random(i if split == "val" else seed * 10 + i)
            data[f"{name}_{split}"] = sample(path, tokenizer, count, rng, seen, skip)
    if output.exists():
        raise FileExistsError(output)
    atomic_json(output, dict(seed=seed, steps=steps, vocab=VOCAB_HASH, rows=data))


def batches(record, mix):
    if record["vocab"] != VOCAB_HASH:
        raise ValueError("Wrong tokenizer")
    steps = record["steps"]
    data = record["rows"]
    train = torch.tensor(data["story_train"]).reshape(steps, 4, 65)
    for pos, source in enumerate(MIXES[mix]):
        if source:
            train[:, pos] = torch.tensor(data[SOURCES[source] + "_train"])
    valid = {name: torch.tensor(data[name + "_val"]) for name in SOURCES}
    for rows in (train.flatten(0, 1), *valid.values()):
        if rows.dtype != torch.long or rows.ndim != 2 or rows.shape[1] != 65 or rows.numel() == 0:
            raise ValueError("Expected 65 integer IDs in every row")
        if rows[:, :-1].min() < 2 or rows.min() < 1 or rows.max() >= 16384:
            raise ValueError("Invalid token or boundary")
    return train, valid


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    prepare(args.output, args.steps, args.seed)
