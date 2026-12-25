"""Match the number of trainable weights for two attention gate refinements."""

import torch
from torch import nn


class GateUpdate(nn.Module):
    """Add a learned logit to each query head or to every channel in each head."""

    def __init__(self, cfg, kind):
        super().__init__()
        if kind not in ("head", "channel") or not cfg.head_gate or cfg.heads % 2:
            raise ValueError("Use head or channel updates with an even number of gated query heads")
        self.kind = kind
        self.heads = cfg.heads
        if kind == "head":
            self.project = nn.Linear(cfg.width, cfg.heads, bias=False)
            nn.init.zeros_(self.project.weight)
        else:
            rank = cfg.heads // 2
            self.project = nn.Sequential(nn.Linear(cfg.width, rank, bias=False), nn.Linear(rank, cfg.width, bias=False))
            nn.init.zeros_(self.project[-1].weight)

    def forward(self, normalized, logits):
        delta = self.project(normalized).unflatten(-1, (self.heads, -1))
        return logits.unsqueeze(-1) + delta


def load_gate_update(base, binding, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != "last-gate-v1" or state["binding"] != binding:
        raise ValueError("Use the matching decoder, tokenizer and gate format")
    block = base.blocks[-1]
    if block.gate_update is not None:
        raise ValueError("The final attention block already has a gate update")
    gate = GateUpdate(base.cfg, state["kind"])
    gate.load_state_dict(state["weights"])
    if not all(torch.isfinite(p).all() for p in gate.parameters()):
        raise ValueError("Nonfinite gate weights")
    block.gate_update = gate.eval().requires_grad_(False)
    return base.eval()
