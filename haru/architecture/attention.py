"""Grouped causal attention and the feed-forward block shared by Haru models."""

import torch
from torch import nn
from torch.nn import functional as F


def aligned_values(values):
    """Keep each value row on a 16-byte boundary for CUDA Flash Attention."""
    elements = 16 // values.element_size()
    if values.storage_offset() % elements or any(s % elements for s in values.stride()[:-1]):
        return values.contiguous()
    return values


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
        self.gate_update = None
        self.q_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.out = nn.Linear(c.width, c.width, bias=False)
        self.post = nn.RMSNorm(c.width, eps=1e-6)
        self.gate_up = nn.Linear(c.width, 2 * c.ffn, bias=False)
        self.down = nn.Linear(c.ffn, c.width, bias=False)

    def forward(self, x, rope, *, memory=None, return_memory=False, first_value=None, cache=None):
        c = self.c
        batch, length, _ = x.shape
        normalized = self.pre(x)
        q, k, v, g = self.qkv_gate(normalized).split([c.width, self.kv, self.kv, c.heads], -1)

        def heads(t):
            return t.view(batch, length, -1, self.dim).transpose(1, 2)

        q = apply_rope(self.q_norm(heads(q)).to(q.dtype), *rope)
        k = apply_rope(self.k_norm(heads(k)).to(k.dtype), *rope)
        v = heads(v)
        if first_value is not None:
            v = (v + first_value) * 0.5
        if memory is not None:
            k, v = memory
        mask = None
        causal = True
        if cache is not None:
            # Store only the native KV heads. Expand for older GPUs after the write.
            keys, values = cache
            keys[:, :, -length:].copy_(k)
            values[:, :, -length:].copy_(v)
            k, v = keys, values
            past = k.size(2) - length
            if past:
                # SDPA's rectangular causal mask aligns to the upper left. New queries
                # are at the right edge, and a single new token can see every key.
                causal = False
                if length > 1:
                    mask = torch.ones(length, k.size(2), dtype=torch.bool, device=x.device).tril_(past)
        projected = (k, v)
        # Flash and math SDPA support native GQA. Older CUDA devices use expanded heads.
        if q.is_cuda and torch.cuda.get_device_capability(q.device)[0] < 8:
            repeats = c.heads // c.kv_heads
            k, v = k.repeat_interleave(repeats, 1), v.repeat_interleave(repeats, 1)
        if v.is_cuda:
            # The 12 gate columns leave alternating BF16 rows only eight-byte aligned.
            v = aligned_values(v)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=q.size(1) != k.size(1))
        y = y.transpose(1, 2)
        if c.head_gate:
            logits = g.unsqueeze(-1) if self.gate_update is None else self.gate_update(normalized, g)
            y = y * logits.sigmoid()
        x = x + self.out(y.flatten(2))
        gate, up = self.gate_up(self.post(x)).chunk(2, -1)
        x = x + self.down(F.silu(gate) * up)
        return (x, projected) if return_memory else x
