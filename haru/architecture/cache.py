"""One append-only KV cache per unpadded dense generation request."""

import torch
from torch.nn import functional as F


class DenseCache:
    def __init__(self, model, *, capacity=None):
        if model.training or not model.cacheable:
            raise ValueError("Use an eval-mode plain dense decoder")
        self.capacity = model.cfg.context if capacity is None else capacity
        if type(self.capacity) is not int or not 1 <= self.capacity <= model.cfg.context:
            raise ValueError("Cache capacity must fit the decoder context")
        self.model = model
        self.length = 0
        self.storage = None

    def layer(self, index, ids, dtype):
        c = self.model.cfg
        if self.storage is None:
            shape = (c.layers, 2, len(ids), c.kv_heads, self.capacity, c.width // c.heads)
            self.storage = torch.empty(shape, device=ids.device, dtype=dtype)
        if self.storage.dtype != dtype or self.storage.device != ids.device or self.storage.size(2) != len(ids):
            raise ValueError("Keep cache batch size, device and precision fixed")
        end = self.length + ids.size(1)
        return self.storage[index, :, :, :, :end]

    @torch.inference_mode()
    def branch(self, count):
        """Copy a single completed prefix into independent continuation slots."""
        if self.storage is None or self.storage.size(2) != 1 or not self.length:
            raise ValueError("Branch from a single populated prefix")
        if type(count) is not int or count < 1:
            raise ValueError("Use a positive branch count")
        if count == 1:
            return
        shape = list(self.storage.shape)
        shape[2] = count
        branches = self.storage.new_empty(shape)
        branches[..., : self.length, :].copy_(self.storage[..., : self.length, :])
        self.storage = branches

    @torch.inference_mode()
    def step(self, ids, *, return_hidden=False):
        """Append one or more tokens and score the next token at the new right edge."""
        if self.model.training or ids.ndim != 2 or not len(ids):
            raise ValueError("Use an eval-mode model and a nonempty batch of token sequences")
        if self.length + ids.size(1) > self.capacity:
            raise ValueError("The next tokens exceed the cache capacity")
        x = self.model.dense_states(ids, cache=self)
        hidden = self.model.norm(x[:, -1])
        logits = F.linear(hidden, self.model.embedding.weight)
        self.length += ids.size(1)
        return (logits, hidden) if return_hidden else logits
