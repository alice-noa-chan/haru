"""Give the last dense block a separately trained peer with tied refinement passes."""

from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from .attention import Block
from .reasoning import EFFORTS


def shared_prefix(base, ids):
    hidden, rope = base.embed(ids)
    for block in base.blocks[:-1]:
        hidden = block(hidden, rope)
    return hidden, rope


def project(base, norm, hidden, positions=None):
    if positions is not None:
        hidden = hidden[positions]
    return F.linear(norm(hidden), base.embedding.weight)


class Peer(nn.Module):
    def __init__(self, base, *, channels=192, parameter_limit=20_000_000):
        super().__init__()
        original = base.blocks[-1]
        if base.cfg.mode != "dense" or base.cfg.value_residual or not 0 < channels <= original.c.ffn:
            raise ValueError("Use a plain dense checkpoint and a valid feed-forward size")
        self.block = Block(replace(original.c, ffn=channels))
        self.norm = nn.RMSNorm(base.cfg.width, eps=1e-6)
        self.norm.load_state_dict(base.norm.state_dict())
        # Preserve matching gate, value and output channels when narrowing the last block.
        state = original.state_dict()
        keep = state["down.weight"].float().norm(dim=0).topk(channels).indices
        state["down.weight"] = state["down.weight"][:, keep]
        state["gate_up.weight"] = state["gate_up.weight"][torch.cat((keep, keep + original.c.ffn))]
        self.block.load_state_dict(state)
        if sum(p.numel() for model in (base, self) for p in model.parameters()) >= parameter_limit:
            raise ValueError("Peer exceeds the parameter budget")

    def passes(self, anchor, rope, steps):
        if steps not in (1, 2, 4, 8):
            raise ValueError("Choose one, two, four or eight passes")
        state = anchor
        for i in range(1, steps + 1):
            if i > 1:
                state = torch.lerp(anchor, state, 0.5)
            state = self.block(state, rope)
            if i in EFFORTS.values():
                yield i, state

    def predict(self, base, anchor, rope, steps, positions=None):
        for _, state in self.passes(anchor, rope, steps):
            pass
        return project(base, self.norm, state, positions)
