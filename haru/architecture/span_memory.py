"""Rank spans from Korean clauses and let the base decoder handle uncertain requests."""

import re
from typing import NamedTuple

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from haru.architecture.story_pointer import Sources

LOCATIONS = ("에게는", "한테는", "에서는", "에는", "에게", "한테", "에서", "에")
SUBJECTS = ("은", "는", "이", "가")
OBJECTS = ("을", "를")
SKIP = {"지금", "이제", "먼저", "다시", "아직", "나중에", "마침내", "그런데", "마지막으로", "그리고"}


class Span(NamedTuple):
    key: tuple[str, ...]
    value: str
    location: bool
    negative: bool
    position: int


def split_word(word):
    for ending in (*LOCATIONS, *SUBJECTS, *OBJECTS, "의"):
        if len(word) > len(ending) and word.endswith(ending):
            return word[: -len(ending)], ending
    return word, ""


def words(text):
    return [split_word(w) for w in re.findall("[가-힣]+", text) if w not in SKIP]


def extract(clause, position):
    """Read a topic or location followed by a short noun phrase. Keep its original spelling."""
    terms = words(clause)
    for i, (_, particle) in enumerate(terms[:-2]):
        if particle not in (*LOCATIONS, *SUBJECTS):
            continue
        key = tuple(s for s, _ in terms[max(0, i - 2) : i + 1])
        phrase = []
        counts = ("하나", "한", "두", "세", "한쪽", "하나만")
        for j, (value, suffix) in enumerate(terms[i + 1 : -1], start=i + 1):
            if phrase and value in counts:
                break
            if terms[j + 1][0] in counts:
                phrase.append(value + suffix)
                break
            if suffix in LOCATIONS or len(phrase) == 3:
                return None
            phrase.append(value)
            if suffix in (*SUBJECTS, *OBJECTS):
                break
        if phrase:
            negative = bool(re.search(r"없|않|못했|아니|아닌|다면|라면", clause))
            return Span(key, " ".join(phrase), particle in LOCATIONS, negative, position)
    return None


def observations(prompt):
    pieces = [s.strip() for s in re.split(r"[,.!?\n。！？]+|(?<=았고) |(?<=었고) |(?<=있고) ", prompt) if s.strip()]
    if len(pieces) < 2:
        return [], []
    *clauses, question = pieces
    spans = [s for i, text in enumerate(clauses) if (s := extract(text, i)) is not None]
    query = {stem for stem, _ in words(question)}
    previous = {stem for stem, _ in words(clauses[-1])}
    asks = bool(re.search(r"(것|물건|물품|소지품|내용물|무엇|뭐|어떤|어느)", question))
    indirect = bool(re.search(r"그곳|거기|그 안|그 속|그 사람|그 아이", question))
    rows = []
    for span in spans:
        key = set(span.key)
        later = any(other.position > span.position and other.key == span.key for other in spans)
        rows.append(
            [
                len(key & query) / len(key),
                key <= query,
                len(key & previous) / len(key),
                key <= previous,
                span.position == len(clauses) - 1,
                span.location,
                span.negative,
                later,
                asks,
                indirect,
                bool(query.intersection(span.value.split())),
            ]
        )
    return [s.value for s in spans], rows


class SpanMemory(nn.Module):
    """Predict one logit per mention. The extra fixed zero logit means defer."""

    def __init__(self):
        super().__init__()
        self.rank = nn.Sequential(nn.Linear(11, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, events):
        return self.rank(events).squeeze(-1)

    def sources(self, prompt, tokenizer):
        names, rows = observations(prompt)
        device = self.rank[0].weight.device
        if not names:
            return None
        events = torch.tensor(rows, device=device, dtype=torch.float32)
        scores = self(events)
        confidence = nn.functional.pad(scores, (1, 0)).softmax(0)[1:].max()
        if not torch.isfinite(confidence) or confidence < 0.9:
            return None
        sequences = [tokenizer.encode(" " + name, add_special_tokens=False).ids for name in names]
        if any(not ids or min(ids) < 2 for ids in sequences):
            return None
        tokens = pad_sequence([torch.tensor(ids) for ids in sequences], batch_first=True, padding_value=-1)
        return Sources(names, tokens.to(device), events)
