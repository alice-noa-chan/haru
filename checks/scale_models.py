"""Parameter-matched Transformer control and three Haru sizes for Korean pilots."""

import math
from dataclasses import replace

import torch
from torch import nn
from torch.nn import functional as F

from haru.architecture import Config, Decoder
from haru.architecture.attention import apply_rope
from haru.profiles import load_profile


def shapes():
    large = load_profile("haru_large").config
    small = replace(large, width=320, layers=13, heads=10, kv_heads=2, ffn=864)
    medium = replace(large, width=576, layers=11, heads=9, kv_heads=3, ffn=1600)
    control = replace(small, kv_heads=small.heads, ffn=1045, full_rope=True, head_gate=False)
    return {"transformer": control, "20m": small, "50m": medium, "100m": large}


class StandardBlock(nn.Module):
    """Pre-normalization, full multi-head attention and a two-projection GELU MLP."""

    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.pre = nn.RMSNorm(cfg.width, eps=1e-6)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.post = nn.RMSNorm(cfg.width, eps=1e-6)
        self.up = nn.Linear(cfg.width, cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.width, bias=False)

    def forward(self, x, rope):
        batch, length, _ = x.shape
        qkv = self.qkv(self.pre(x)).view(batch, length, 3, self.heads, -1)
        q, k, v = qkv.transpose(1, 3).unbind(2)
        signal = F.scaled_dot_product_attention(apply_rope(q, *rope), apply_rope(k, *rope), v, is_causal=True)
        x = x + self.out(signal.transpose(1, 2).flatten(2))
        return x + self.down(F.gelu(self.up(self.post(x))))


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab, cfg.width)
        self.blocks = nn.ModuleList(StandardBlock(cfg) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.width, eps=1e-6)
        dim = cfg.width // cfg.heads
        angles = torch.outer(torch.arange(cfg.context).float(), 10000 ** (-torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:
            for projection in (block.out, block.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * cfg.layers))

    def forward(self, ids, *, positions=None, bypass=False):
        length = ids.size(1)
        if not 0 < length <= self.cfg.context:
            raise ValueError("Invalid input length")
        x = self.embedding(ids)
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        rope = self.cos[:length].to(dtype), self.sin[:length].to(dtype)
        for block in self.blocks:
            x = block(x, rope)
        if positions is not None:
            x = x[positions]
        return F.linear(self.norm(x), self.embedding.weight)


def build(name):
    config = shapes()[name]
    if name == "transformer":
        return Transformer(config)
    return Decoder(config, parameter_limit=100_000_000)


class Study:
    """Use a distinct checkpoint identity for every comparison shape."""

    def __init__(self, name):
        self.name = name
        self.config = shapes()[name]

    def identity(self):
        return dict(profile="study-" + self.name, language="ko")

    def build(self, *, checkpoint_blocks=False):
        if checkpoint_blocks:
            raise ValueError("The matched study does not recompute activations")
        return build(self.name)


def linear_weights(model):
    """These matrices and the tied vocabulary projection run once per token."""
    return model.embedding.weight.numel() + sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
