"""Estimate the value of another peer pass from the current predictions alone."""

import torch
from torch import nn

from .peer import project, shared_prefix
from .peer_gate import statistics
from .reasoning import EFFORTS


class StopRule(nn.Module):
    """Fit a linear estimate of the gain now and at the next checkpoint."""

    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(12))
        self.register_buffer("scale", torch.ones(12))
        self.weights = nn.Linear(12, 2).requires_grad_(False)
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)

    @torch.no_grad()
    def fit(self, features, values):
        if features.ndim != 2 or len(features) < 2 or values.shape != (len(features), 2):
            raise ValueError("Need a pair of gain labels per training example")
        self.center.copy_(features.mean(0))
        self.scale.copy_(features.std(0).clamp_min(1e-5))
        x = ((features - self.center) / self.scale).double()
        y = values.double()
        gram = x.T @ x
        gram.diagonal().add_(0.01 * len(x))
        beta = torch.linalg.solve(gram, x.T @ (y - y.mean(0)))
        if not torch.isfinite(beta).all():
            raise ValueError("Non-finite stopping rule")
        self.weights.weight.copy_(beta.T)
        self.weights.bias.copy_(y.mean(0))

    def forward(self, features):
        return self.weights((features - self.center) / self.scale)


def decide(gains, depth, limit):
    now, later = gains.unbind(-1)
    more = (depth < limit) & (later > now.clamp_min(0))
    return now > 0, more


class JointPeerDecoder(nn.Module):
    def __init__(self, base, peer, *, parameter_limit=20_000_000):
        super().__init__()
        self.base, self.peer, self.cfg = base, peer, base.cfg
        self.rules = nn.ModuleDict({str(n): StopRule() for n in (1, 2, 4, 8)})
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError("The stopping rules exceed the parameter budget")

    def forward(self, ids, *, positions=None, effort="none", adaptive=False, inspect=False):
        limit = EFFORTS[effort]
        if limit == 0:
            draft = self.base(ids, positions=positions)
            return (draft, torch.zeros_like(draft[..., 0], dtype=torch.long)) if inspect else draft
        anchor, rope = shared_prefix(self.base, ids)
        draft = project(self.base, self.base.norm, self.base.blocks[-1](anchor, rope), positions).float()
        active = torch.ones_like(draft[..., 0], dtype=torch.bool)
        used = torch.zeros_like(active, dtype=torch.long)
        scores = draft
        for depth, state in self.peer.passes(anchor, rope, limit):
            if not adaptive and depth < limit:
                continue
            advice = project(self.base, self.peer.norm, state, positions).float()
            blend = torch.lerp(draft, advice, 0.25)
            if not adaptive:
                scores = blend
                used.fill_(depth)
                break
            gains = self.rules[str(depth)](statistics(draft, advice, depth))
            accept, more = decide(gains, depth, limit)
            # Record only completed decisions. Other positions may need further passes.
            scores = torch.where((active & ~more & accept).unsqueeze(-1), blend, scores)
            used.masked_fill_(active, depth)
            active = active & more
            if not active.any():
                break
        return (scores, used) if inspect else scores
