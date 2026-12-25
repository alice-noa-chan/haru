"""Predict the opening word of a continuation from the story, without an answer list."""

import re
from typing import NamedTuple

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from haru.architecture.story_memory import parts

PARTICLES = ("에게는", "에게", "한테", "는", "은", "가", "이", "의", "을", "를")


def words(sentence):
    for word in re.findall(r"[가-힣]+", sentence):
        if len(word) < 2:
            continue
        for ending in PARTICLES:
            if word.endswith(ending) and len(word) >= len(ending) + 2:
                yield word[: -len(ending)], ending
                break
        else:
            yield word, ""


class Sources(NamedTuple):
    names: list[str]
    tokens: torch.Tensor
    events: torch.Tensor


class StoryPointer(nn.Module):
    """Update a recurrent state per distinct word using only completed story sentences."""

    def __init__(self, symbols, width=32, *, latest=False):
        super().__init__()
        self.symbols = list(symbols)
        self.latest = latest
        self.input_size = 7 + len(self.symbols)
        if latest:
            self.event = nn.Sequential(nn.Linear(self.input_size + 1, width), nn.SiLU())
            self.decay = nn.Parameter(torch.tensor(0.0))
        else:
            self.cell = nn.GRUCell(self.input_size, width)
        self.read = nn.Linear(width, 1)

    def sources(self, prompt, tokenizer):
        sentences, question = parts(prompt)
        query = {w for w, _ in words(question)}
        clauses = [list(words(s)) for s in sentences]
        names = list(dict.fromkeys(w for clause in clauses for w, _ in clause))
        if not names:
            raise ValueError("No Korean source words in the story")
        device = self.read.weight.device
        rows = [torch.tensor(tokenizer.encode(" " + w).ids) for w in names]
        tokens = pad_sequence(rows, batch_first=True, padding_value=-1).to(device)
        events = torch.zeros(len(names), len(sentences), self.input_size)
        for j, (sentence, clause) in enumerate(zip(sentences, clauses, strict=True)):
            shared = query.intersection(w for w, _ in clause)
            events[:, j, 7:] = torch.tensor([c in sentence for c in self.symbols])
            for i, name in enumerate(names):
                endings = {suffix for word, suffix in clause if word == name}
                events[i, j, :7] = torch.tensor(
                    [
                        bool(shared - {name}),
                        name in query,
                        bool(endings),
                        bool(endings.intersection(("에게", "에게는", "한테"))),
                        bool(endings.intersection(("가", "이", "는", "은", "의"))),
                        bool(endings.intersection(("을", "를"))),
                        "" in endings,
                    ]
                )
        return Sources(names, tokens, events.to(device))

    def forward(self, events, lengths=None):
        if self.latest:
            return self.latest_scores(events, lengths)
        state = events.new_zeros(len(events), self.cell.hidden_size)
        for index, event in enumerate(events.unbind(1)):
            updated = self.cell(event, state)
            state = updated if lengths is None else torch.where((lengths > index)[:, None], updated, state)
        return self.read(state).squeeze(-1)

    def latest_scores(self, events, lengths):
        """Read the last occurrence and discount older mentions by a learned amount."""
        positions = torch.arange(events.size(1), device=events.device)
        end = positions[-1] if lengths is None else lengths[:, None] - 1
        present = (events[:, :, 2] > 0) & (positions <= end)
        last = torch.where(present, positions, -1).amax(1)
        row = torch.arange(len(events), device=events.device)
        local = events[row, last.clamp_min(0)]
        # Distinguish an earlier occurrence from a first mention, independently of story length.
        previous = (present.sum(1) > 1).to(local.dtype)
        state = self.event(torch.cat((local, previous[:, None]), 1))
        age = end.flatten() - last
        scores = self.read(state).squeeze(-1) - torch.nn.functional.softplus(self.decay) * age
        return scores.masked_fill(last < 0, -torch.inf)


def copy_distribution(logits, tokens, history, source_scores):
    """Mix a soft copy distribution with next-token probabilities at the decoder output."""
    step = history.size(1)
    base = logits.float().softmax(-1)
    if step >= tokens.size(1):
        return base
    # A completed word competes with longer matches and releases control to the decoder.
    matched = (history[:, None, :] == tokens[None, :, :step]).all(-1)
    scores = source_scores.expand(len(history), -1).masked_fill(~matched, -torch.inf)
    # One additional logit allows ordinary generation even before the first matching token.
    weights = torch.nn.functional.pad(scores.float(), (0, 1)).softmax(-1)
    next_ids = tokens[:, step]
    copy = weights[:, :-1] * (next_ids >= 0)
    released = weights[:, -1:] + weights[:, :-1][:, next_ids < 0].sum(1, keepdim=True)
    mixture = base * released
    return mixture.scatter_add(1, next_ids.clamp_min(0).expand(len(history), -1), copy)
