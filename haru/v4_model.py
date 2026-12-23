"""Causal v4 decoder for full-window training and likelihood scoring."""

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 8192
    width: int = 320
    layers: int = 16
    heads: int = 10
    kv_heads: int = 2
    ffn: int = 832
    context: int = 1024
    mode: str = "dense"
    steps: int = 1
    rank: int = 64
    full_rope: bool = False
    head_gate: bool = True
    smear: bool = False
    taper: int = 0
    value_residual: bool = False
    fixed_memory: bool = False
    shared_review: bool = False
    depth_mix: bool = False

    def __post_init__(self):
        if (
            min(self.vocab, self.width, self.heads, self.kv_heads, self.context, self.ffn, self.rank, self.steps) < 1
            or self.layers < 4
        ):
            raise ValueError("Use positive dimensions and at least four layers")
        if self.heads % self.kv_heads or self.width % (4 * self.heads):
            raise ValueError("GQA needs whole groups and half-head RoPE needs pairs")
        if self.mode not in {"dense", "control", "loop", "hunsu"}:
            raise ValueError("Unknown decoder path")
        if self.mode in {"dense", "control"} and self.steps != 1:
            raise ValueError("Only loop and hunsu support multiple steps")
        if (self.fixed_memory or self.shared_review or self.depth_mix) and self.mode != "hunsu":
            raise ValueError("Review options require Hunsu")
        if self.taper < 0 or self.ffn <= self.taper * (self.layers - 1):
            raise ValueError("The narrowest FFN must be positive")
        if self.depth_mix and self.layers < 7:
            raise ValueError("Depth mixing needs three distinct anchor depths")


def apply_rope(x, cos, sin):
    active, rest = x.split([2 * cos.size(-1), x.size(-1) - 2 * cos.size(-1)], -1)
    a, b = active.chunk(2, -1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), -1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.dim = c.width // c.heads
        self.kv = self.dim * c.kv_heads
        self.pre = nn.RMSNorm(c.width, eps=1e-6)
        self.qkv_gate = nn.Linear(c.width, c.width + 2 * self.kv + c.heads, bias=False)
        self.q_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.out = nn.Linear(c.width, c.width, bias=False)
        self.post = nn.RMSNorm(c.width, eps=1e-6)
        self.gate_up = nn.Linear(c.width, 2 * c.ffn, bias=False)
        self.down = nn.Linear(c.ffn, c.width, bias=False)

    def forward(self, x, rope, *, memory=None, return_memory=False, first_value=None):
        c = self.c
        batch, length, _ = x.shape
        q, k, v, g = self.qkv_gate(self.pre(x)).split([c.width, self.kv, self.kv, c.heads], -1)

        def heads(t):
            return t.view(batch, length, -1, self.dim).transpose(1, 2)

        q = apply_rope(self.q_norm(heads(q)).to(q.dtype), *rope)
        k = apply_rope(self.k_norm(heads(k)).to(k.dtype), *rope)
        v = heads(v)
        if first_value is not None:
            v = (v + first_value) * 0.5
        if memory is not None:
            k, v = memory
        projected = (k, v)
        # Flash and math SDPA support native GQA. Older CUDA devices use expanded heads.
        if q.is_cuda and torch.cuda.get_device_capability(q.device)[0] < 8:
            repeats = c.heads // c.kv_heads
            k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=q.size(1) != k.size(1))
        y = y.transpose(1, 2)
        if c.head_gate:
            y = y * g.sigmoid().unsqueeze(-1)
        x = x + self.out(y.flatten(2))
        gate, up = self.gate_up(self.post(x)).chunk(2, -1)
        x = x + self.down(F.silu(gate) * up)
        return (x, projected) if return_memory else x


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.cfg = c
        self.embedding = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(
            Block(replace(c, ffn=c.ffn + c.taper * (c.layers - 1 - 2 * i), taper=0)) for i in range(c.layers)
        )
        if c.smear:
            self.mix_previous = nn.Parameter(torch.zeros(c.width))
        if c.depth_mix:
            self.mix_depth = nn.Parameter(torch.zeros(3))
        self.norm = nn.RMSNorm(c.width, eps=1e-6)
        if c.mode == "hunsu":
            self.edit = nn.Linear(3 * c.width, 1)
            self.delta = nn.Sequential(
                nn.Linear(c.width, c.rank, bias=False), nn.SiLU(), nn.Linear(c.rank, c.width, bias=False)
            )
            nn.init.constant_(self.edit.bias, -2.0)
        rotary = c.width // c.heads // (1 if c.full_rope else 2)
        angles = torch.outer(torch.arange(c.context).float(), 10000 ** (-torch.arange(0, rotary, 2).float() / rotary))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        for b in self.blocks:
            for projection in (b.out, b.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * c.layers))
        if sum(p.numel() for p in self.parameters()) >= 20_000_000:
            raise ValueError("The v4 pilot requires fewer than 20M parameters")

    def readout(self, x, rope, positions=None):
        x = self.blocks[-1](self.blocks[-2](x, rope), rope)
        if positions is not None:
            x = x[positions]
        return F.linear(self.norm(x), self.embedding.weight)

    def forward(self, ids, *, bypass=False, compare=False, positions=None):
        if compare and (bypass or self.cfg.mode != "hunsu"):
            raise ValueError("Only an active Hunsu path can return a comparison")
        length = ids.size(1)
        if not 0 < length <= self.cfg.context:
            raise ValueError("Invalid input length")
        x = self.embedding(ids)
        if self.cfg.smear:
            x = x + self.mix_previous.tanh() * F.pad(x[:, :-1], (0, 0, 1, 0))
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        rope = (self.cos[:length].to(dtype), self.sin[:length].to(dtype))
        first_value = None
        anchors = []
        stem = self.cfg.layers - 4
        for i in range(stem):
            if i == 0 and self.cfg.value_residual:
                x, (_, first_value) = self.blocks[i](x, rope, return_memory=True)
            else:
                x = self.blocks[i](x, rope, first_value=first_value)
            if self.cfg.depth_mix and i + 1 in (stem // 3, 2 * stem // 3, stem):
                anchors.append(x)
        anchor = x
        player = self.blocks[-4](anchor, rope)
        critic = self.blocks[-3]
        x = player
        if not bypass and self.cfg.mode != "control":
            if self.cfg.mode == "hunsu":
                if self.cfg.shared_review:
                    critic = self.blocks[-4]
                source = anchor
                if self.cfg.depth_mix:
                    source = sum(
                        weight * state for weight, state in zip(self.mix_depth.softmax(0), anchors, strict=True)
                    )
                if self.cfg.shared_review:
                    source = source + 0.5 * player.detach()
                review, kv = critic(source, rope, return_memory=True)
                for _ in range(1, self.cfg.steps):
                    review = critic(
                        review + 0.5 * (player.detach() + source), rope, memory=kv if self.cfg.fixed_memory else None
                    )
                diff = review - player
                edit = self.edit(torch.cat((player, review, diff), -1))
                x = player + edit.sigmoid() * self.delta(diff)
                if compare:
                    with torch.no_grad():
                        draft = self.readout(player, rope, positions)
                    gate = edit.squeeze(-1)
                    return self.readout(x, rope, positions), draft, gate if positions is None else gate[positions]
            else:
                for _ in range(self.cfg.steps):
                    x = critic(x, rope)
        return self.readout(x, rope, positions)
