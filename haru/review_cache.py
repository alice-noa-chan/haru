"""Incremental decoding for a fixed number of review passes."""

import torch
from torch.nn import functional as F

from haru.architecture.reasoning import EFFORTS, PATHS


class ReviewCache:
    """Each pass sees its own earlier keys and values, including the independent reviewer."""

    def __init__(self, model, effort, capacity, path="hybrid"):
        if model.training or not EFFORTS.get(effort) or path not in PATHS:
            raise ValueError("Use a fixed positive review effort in evaluation mode")
        self.model = model
        self.dense = model.base.new_cache(capacity=capacity)
        self.steps = EFFORTS[effort]
        self.path = path
        self.extra = None

    @property
    def length(self):
        return self.dense.length

    def caches(self, ids, dtype):
        end = self.length + ids.size(1)
        if self.extra is None:
            self.extra = []
            for block in (self.model.base.blocks[-3], self.model.hunsu.review):
                shape = (self.steps, 2, len(ids), block.c.kv_heads, self.dense.capacity, block.dim)
                self.extra.append(torch.empty(shape, device=ids.device, dtype=dtype))
        return list(zip(*(bank[:, :, :, :, :end] for bank in self.extra), strict=True))

    @torch.inference_mode()
    def step(self, ids):
        if self.model.training or ids.ndim != 2 or not ids.numel() or self.length + ids.size(1) > self.dense.capacity:
            raise ValueError("Use a nonempty batch within the review cache capacity in evaluation mode")
        base = self.model.base
        state, rope = base.embed(ids, offset=self.length)

        def apply(index, x):
            return base.blocks[index](x, rope, cache=self.dense.layer(index, ids, rope[0].dtype))

        for index in range(len(base.blocks) - 3):
            state = apply(index, state)
        anchor = state
        state = apply(-3, anchor)
        for state, _, _, _ in self.model.refinements(
            anchor, state, rope, self.steps, self.path, caches=self.caches(ids, rope[0].dtype)
        ):
            pass
        state = apply(-1, apply(-2, state))
        self.dense.length += ids.size(1)
        return F.linear(base.norm(state[:, -1]), base.embedding.weight)
