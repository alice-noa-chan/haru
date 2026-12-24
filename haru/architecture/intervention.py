"""Decide whether a frozen reader's proposed edit is worth accepting."""

import torch
from torch import nn

from .association import AssociationHead, evidence

STRENGTHS = (0.0, 0.25, 0.5, 1.0)
# The first eight statistics are available before looking up any source.
PRIOR = 8
STATS = 20


def distribution(logits):
    logp = logits.float().log_softmax(1)
    values, indices = logp.topk(2, dim=1)
    entropy = -(logp.exp() * logp).sum(1)
    return logp, indices[:, 0], values[:, 0], values[:, 0] - values[:, 1], entropy


def before_review(hidden, ids, last, draft):
    logp, top, peak, margin, entropy = distribution(draft)
    pos = torch.arange(ids.size(1), device=ids.device)
    visible = pos[None, :] <= last[:, None]
    same = (ids == top[:, None]) & visible
    current = ids.gather(1, last[:, None]).squeeze(1)
    repeats = ((ids == current[:, None]) & visible).sum(1)
    distance = (last - (same * pos).amax(1)) / (last + 1)
    cols = (
        peak,
        margin,
        entropy,
        same.any(1),
        same.sum(1).float().log1p(),
        distance,
        repeats.float().log1p(),
        (last + 1).float().log(),
    )
    return torch.stack(cols, dim=1), logp, top, hidden


class Proposal(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.reader = AssociationHead(right=6)
        self.reader.load_state_dict(weights["head"])
        self.register_buffer("table", weights["table"])
        self.cutoff = weights["threshold"]
        self.requires_grad_(False)

    def forward(self, hidden, ids, last, draft):
        prior, logp, top, state = before_review(hidden, ids, last, draft)
        windows, visible = evidence(self.table, ids, last, right=6)
        weights = self.reader.weights(windows, visible)
        proposed = draft.scatter_add(1, ids, 10 * weights)
        _, new_top, peak, margin, entropy = distribution(proposed)
        best, index = weights.max(1)
        choice = ids.gather(1, index[:, None]).squeeze(1)
        same = (ids == choice[:, None]) & visible
        source_logp = logp.gather(1, choice[:, None]).squeeze(1)
        concentration = weights.square().sum(1)
        cols = (
            best,
            weights.sum(1),
            concentration,
            index / (last + 1),
            same.sum(1).float().log1p(),
            source_logp,
            top == choice,
            new_top == choice,
            new_top != top,
            peak,
            margin,
            entropy,
        )
        features = torch.cat((prior, torch.stack(cols, dim=1), state.float()), dim=1)
        return features, proposed


class Decision(nn.Module):
    def __init__(self, width, inputs="full", outputs=1):
        super().__init__()
        if inputs not in ("stats", "prior", "full"):
            raise ValueError("Unknown decision features")
        self.inputs = inputs
        dim = {"prior": width + PRIOR, "full": width + STATS, "stats": STATS}[inputs]
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(dim))
        self.net = (
            nn.Linear(dim, outputs)
            if inputs == "stats"
            else nn.Sequential(nn.Linear(dim, 32), nn.SiLU(), nn.Linear(32, outputs))
        )

    def select(self, features):
        if self.inputs == "stats":
            return features[:, :STATS]
        if self.inputs == "prior":
            return torch.cat((features[:, :PRIOR], features[:, STATS:]), 1)
        return features

    @torch.no_grad()
    def normalize_from(self, features):
        x = self.select(features)
        self.mean.copy_(x.mean(0))
        self.scale.copy_(x.std(0, unbiased=False).clamp_min(0.01))

    def forward(self, features):
        selected = self.select(features)
        return self.net(((selected - self.mean) / self.scale).clamp(-6, 6))
