"""Compare the two most likely tokens while preserving their total probability."""

import torch
from torch import nn
from torch.nn import functional as F

from .candidates import correction, extract

SOURCES = ("draft", "context", "combined")


class Duel(nn.Module):
    def __init__(self, source):
        super().__init__()
        if source not in SOURCES:
            raise ValueError("Unknown pair comparison source")
        self.source = source
        features = [1] * 5 + [int(source != "draft")] * 8 + [int(source == "combined")] * 3
        self.register_buffer("mask", torch.tensor(features), persistent=False)
        self.network = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, fields):
        pair = fields[:, :2] * self.mask
        # Score the difference between these two options in a single decision.
        return 2 * self.network(pair.flatten(1)).squeeze(1).tanh()


def compare_pair(values, adjustment, wide=None):
    pair = values[:, :2]
    delta = torch.stack((torch.zeros_like(adjustment), adjustment), 1)
    if wide is None:
        return correction(pair, delta)
    # Retain the pair's total mass after the wide edit. Replace its internal odds.
    edited = pair + wide[:, :2]
    within = F.log_softmax(pair + delta, 1) - F.log_softmax(edited, 1)
    return torch.cat((wide[:, :2] + within, wide[:, 2:]), 1)


class DuelDecoder(nn.Module):
    def __init__(self, base, duel, wide=None, *, parameter_limit=20_000_000):
        super().__init__()
        self.base, self.duel, self.wide, self.cfg = base, duel, wide, base.cfg
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError("Pair comparison exceeds the parameter budget")

    def forward(self, ids, *, positions=None):
        logits, tokens, values, fields = extract(self.base, ids, positions, count=32)
        wide = None if self.wide is None else correction(values, self.wide(fields)[0])
        change = compare_pair(values, self.duel(fields), wide)
        return logits.reshape(-1, self.cfg.vocab).scatter_add(1, tokens[:, : change.size(1)], change).view_as(logits)
