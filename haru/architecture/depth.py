"""Predict a token's review budget from its causal dense state."""

import torch
from torch import nn
from torch.nn import functional as F

from .reasoning import EFFORTS


class DepthPolicy(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 4))
        self.register_buffer("budgets", torch.tensor(list(EFFORTS.values())))

    def forward(self, state):
        hidden = F.rms_norm(state, (state.size(-1),))
        return F.pad(self.net(hidden), (1, 0))

    def limits(self, state, price=0.0, cap="xhigh"):
        values = self(state) - price * self.budgets
        values = values.masked_fill(self.budgets > EFFORTS[cap], -torch.inf)
        return self.budgets[values.argmax(-1)]


def routed_logits(model, ids, policy, *, price=0.0, cap="xhigh", positions=None):
    anchor, state, rope = model.draft_state(ids)
    limits = policy.limits(state, price, cap)
    passes = 0
    for state, _, _, _ in model.refinements(anchor, state, rope, EFFORTS[cap], limits=limits):
        passes += 1
    return model.base.readout(state, rope, positions), limits, passes
