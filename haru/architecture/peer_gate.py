"""Estimate whether changing the draft will improve its next-token log probability."""

import torch
from torch import nn
from torch.nn import functional as F

from .peer import project, shared_prefix
from .reasoning import EFFORTS


def statistics(draft, peer, depth):
    """Use only the two predictions and the number of completed passes."""
    a, b = draft.float().log_softmax(-1), peer.float().log_softmax(-1)
    first, second = a.topk(2), b.topk(2)
    u, v = first.indices[..., :1], second.indices[..., :1]
    p, q = a.exp(), b.exp()
    return torch.stack(
        (
            first.values[..., 0],
            second.values[..., 0],
            first.values[..., 0] - first.values[..., 1],
            second.values[..., 0] - second.values[..., 1],
            (u == v).squeeze(-1).float(),
            a.gather(-1, v).squeeze(-1),
            b.gather(-1, u).squeeze(-1),
            -(p * a).sum(-1),
            -(q * b).sum(-1),
            (p * (a - b)).sum(-1),
            (q * (b - a)).sum(-1),
            torch.full_like(a[..., 0], depth),
        ),
        -1,
    )


def choices(gains, *, signed=False):
    """Use an exact zero for keeping the draft, including ties with zero."""
    options = gains if signed else gains[..., :1]
    best = F.pad(options, (1, 0)).argmax(-1)
    return ((best == 1).float() - (best == 2).float()) * 0.25


class PeerGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(12))
        self.register_buffer("scale", torch.ones(12))
        self.net = nn.Sequential(nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 2))

    def forward(self, features):
        return self.net(((features - self.mean) / self.scale).clamp(-8, 8))


def revise(draft, peer, amount):
    return torch.lerp(draft.float(), peer.float(), amount.unsqueeze(-1))


class PeerDecoder(nn.Module):
    def __init__(self, base, peer, gate, *, parameter_limit=20_000_000):
        super().__init__()
        self.base, self.peer, self.gate = base, peer, gate
        self.cfg = base.cfg
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError("Peer and decision exceed the parameter budget")

    def forward(self, ids, *, positions=None, effort="none", signed=False):
        depth = EFFORTS[effort]
        if depth == 0:
            return self.base(ids, positions=positions)
        anchor, rope = shared_prefix(self.base, ids)
        draft = project(self.base, self.base.norm, self.base.blocks[-1](anchor, rope), positions)
        peer = self.peer.predict(self.base, anchor, rope, depth, positions)
        gains = self.gate(statistics(draft, peer, depth))
        return revise(draft, peer, choices(gains, signed=signed))
