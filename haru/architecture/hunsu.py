"""A small independent causal reviewer and a token-level update gate."""

from dataclasses import replace

import torch
from torch import nn

from .attention import Block


class Hunsu(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # Keep the head dimension so the reviewer can reuse the backbone's RoPE.
        heads = min(4, cfg.heads)
        width = heads * (cfg.width // cfg.heads)
        small = replace(cfg, width=width, heads=heads, kv_heads=1, ffn=2 * width)
        self.project = nn.Linear(cfg.width, width, bias=False)
        self.review = Block(small)
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.gate = nn.Linear(3 * width, 1)
        self.update = nn.Linear(width, cfg.width, bias=False)
        nn.init.normal_(self.update.weight, std=0.002)
        nn.init.zeros_(self.gate.bias)

    def compare(self, state, proposal, opinion):
        # Compare both alternatives in the same space. A loop-only pass has no second opinion.
        current = self.norm(self.project(state))
        idea = self.norm(self.project(proposal))
        peer = idea if opinion is None else self.norm(opinion)
        features = torch.cat((current, peer - idea, (peer - current).abs()), dim=-1)
        gate = 4 * torch.tanh(self.gate(features).float() / 4)
        difference = (peer + idea) * 0.5 - current if opinion is not None else idea - current
        # A small bounded residual prevents one step from replacing the dense state.
        scale = state.float().square().mean(-1, keepdim=True).clamp_min(1e-8).sqrt()
        delta = 0.25 * scale * self.update(difference).tanh()
        return delta.to(state.dtype), gate.squeeze(-1)
