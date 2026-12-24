"""Revisit the causal prefix and suggest tokens that have supporting evidence."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .reasoning import EFFORTS


def repeat_features(ids, last, span=6):
    """Match recent query tokens to tokens before each possible source."""
    positions = torch.arange(ids.size(1), device=ids.device)
    recent = last[:, None] - torch.arange(span, device=ids.device)
    query = ids.gather(1, recent.clamp_min(0))
    matches = (ids[:, :, None] == query[:, None, :]) & (positions[None, :, None] < recent[:, None, :])
    # At source i, inspect the previous one to six tokens for a matching key.
    return F.pad(matches.float(), (0, 0, span, 0)).unfold(1, span, 1)[:, : ids.size(1)].flatten(2)


class RecallHead(nn.Module):
    """A shared attention read over fixed decoder states with an optional exact-match signal."""

    def __init__(self, width, rank=64):
        super().__init__()
        self.query = nn.Linear(width, rank, bias=False)
        self.keys = nn.Linear(width, rank, bias=False)
        self.feedback = nn.Linear(rank, rank, bias=False)
        self.links = nn.Linear(36, 1, bias=False)
        self.gate = nn.Linear(width, 1)
        nn.init.zeros_(self.links.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.0)

    def forward(self, hidden, ids, last, draft, *, effort, linked=True):
        steps = EFFORTS[effort]
        if not steps:
            return draft
        query_state = hidden[torch.arange(len(ids), device=ids.device), last]
        initial = self.query(query_state)
        query = initial
        keys = self.keys(hidden)
        valid = torch.arange(ids.size(1), device=ids.device)[None, :] <= last[:, None]
        bias = self.links(repeat_features(ids, last)).squeeze(-1) if linked else 0.0
        for step in range(steps):
            scores = (keys * query[:, None, :]).sum(-1) / math.sqrt(keys.size(-1)) + bias
            attention = scores.masked_fill(~valid, -torch.inf).softmax(-1)
            if step + 1 < steps:
                opinion = (keys * attention[:, :, None]).sum(1)
                query = initial + self.feedback(opinion).tanh()
        # The sum of logit increases across the vocabulary cannot exceed eight.
        strength = 8 * self.gate(query_state).sigmoid()
        return draft.scatter_add(1, ids, (strength * attention).to(draft.dtype))


def dense_features(base, ids):
    if base.cfg.mode != "dense" or base.cfg.value_residual:
        raise ValueError("Use a plain dense model")
    hidden, rope = base.embed(ids)
    for block in base.blocks:
        hidden = block(hidden, rope)
    return base.norm(hidden)


def last_logits(base, hidden, last):
    rows = torch.arange(len(hidden), device=hidden.device)
    return F.linear(hidden[rows, last], base.embedding.weight)
