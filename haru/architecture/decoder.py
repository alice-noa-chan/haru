"""Causal decoder for training, likelihood scoring and incremental generation."""

import math
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .attention import Block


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


class Decoder(nn.Module):
    def __init__(self, c, *, parameter_limit=20_000_000, checkpoint_blocks=False):
        super().__init__()
        if checkpoint_blocks and (c.mode != "dense" or c.value_residual):
            raise ValueError("Block checkpointing needs the standard dense decoder")
        self.checkpoint_blocks = checkpoint_blocks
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
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError(f"Use fewer than {parameter_limit:,} parameters for this profile")

    def readout(self, x, rope, positions=None):
        x = self.blocks[-1](self.blocks[-2](x, rope), rope)
        if positions is not None:
            x = x[positions]
        return F.linear(self.norm(x), self.embedding.weight)

    def embed(self, ids, *, offset=0):
        length = ids.size(1)
        if offset < 0 or not 0 < length <= self.cfg.context - offset:
            raise ValueError("Invalid input length")
        x = self.embedding(ids)
        if self.cfg.smear:
            x = x + self.mix_previous.tanh() * F.pad(x[:, :-1], (0, 0, 1, 0))
        dtype = torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype
        span = slice(offset, offset + length)
        rope = (self.cos[span].to(dtype), self.sin[span].to(dtype))
        return x, rope

    @property
    def cacheable(self):
        return self.cfg.mode == "dense" and not self.cfg.value_residual and not self.cfg.smear

    def new_cache(self, *, capacity=None):
        from .cache import DenseCache

        return DenseCache(self, capacity=capacity)

    def dense_states(self, ids, *, bypass=False, cache=None):
        """Run the standard dense stack, optionally omitting the historical critic block."""
        if self.cfg.mode != "dense" or self.cfg.value_residual:
            raise ValueError("Use the standard dense path")
        x, rope = self.embed(ids, offset=0 if cache is None else cache.length)
        recompute = self.checkpoint_blocks and self.training and torch.is_grad_enabled() and cache is None
        for i, block in enumerate(self.blocks):
            if bypass and i == self.cfg.layers - 3:
                continue
            if recompute:
                # Save the block input and rebuild the attention and FFN activations during backward.
                x = checkpoint(block, x, rope, use_reentrant=False)
            else:
                kv = None if cache is None else cache.layer(i, ids, rope[0].dtype)
                x = block(x, rope, cache=kv)
        return x

    def token_losses(self, ids, targets, *, pad=-100, chunk, bypass=False):
        """Bound the output projection and recompute each chunk during backward."""
        if chunk < 1 or ids.shape != targets.shape:
            raise ValueError("Use a positive token chunk and matching inputs and targets")
        hidden = self.norm(self.dense_states(ids, bypass=bypass)).flatten(0, 1)
        labels = targets.flatten()
        if pad != -100:
            real = labels != pad
            hidden, labels = hidden[real], labels[real]

        def project_loss(x, y, weight):
            return F.cross_entropy(F.linear(x, weight), y, reduction="none")

        parts = []
        for x, y in zip(hidden.split(chunk), labels.split(chunk), strict=True):
            if torch.is_grad_enabled():
                loss = checkpoint(
                    project_loss, x, y, self.embedding.weight, use_reentrant=False, preserve_rng_state=False
                )
            else:
                loss = project_loss(x, y, self.embedding.weight)
            parts.append(loss)
        losses = torch.cat(parts)
        if pad != -100:
            losses = losses.new_zeros(targets.numel()).masked_scatter(real, losses)
        return losses.view_as(targets)

    def forward(self, ids, *, bypass=False, compare=False, positions=None):
        if compare and (bypass or self.cfg.mode != "hunsu"):
            raise ValueError("Only an active Hunsu path can return a comparison")
        if self.cfg.mode == "dense" and not self.cfg.value_residual:
            x = self.dense_states(ids, bypass=bypass)
            if positions is not None:
                x = x[positions]
            return F.linear(self.norm(x), self.embedding.weight)
        x, rope = self.embed(ids)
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
