"""Choose a peer depth from the dense prediction before computing advice."""

import torch
from torch import nn
from torch.nn import functional as F

from .reasoning import EFFORTS

DEPTHS = tuple(EFFORTS.values())
COST = 0.0002
FEATURES = 10


def features(ids, anchor, final, logits):
    logp = logits.float().log_softmax(-1)
    top = logp.topk(5)
    first = top.values[..., 0]
    p = logp.exp()
    entropy = -(p * logp).sum(-1)
    a, b = anchor.float(), final.float()
    scale = a.norm(dim=-1).clamp_min(1e-6)
    return torch.stack(
        (
            first,
            first - top.values[..., 1],
            first - top.values[..., 4],
            entropy,
            (p * logp.square()).sum(-1) - entropy.square(),
            logp.gather(-1, ids.unsqueeze(-1)).squeeze(-1),
            (top.indices[..., 0] == ids).float(),
            F.cosine_similarity(a, b, dim=-1),
            b.norm(dim=-1) / scale,
            (b - a).norm(dim=-1) / scale,
        ),
        dim=-1,
    )


class DepthRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(FEATURES))
        self.register_buffer("scale", torch.ones(FEATURES))
        self.gains = nn.Linear(FEATURES, len(DEPTHS) - 1)

    def forward(self, x, effort, *, cost=COST):
        limit = DEPTHS.index(EFFORTS[effort])
        if limit == 0:
            return torch.zeros(x.shape[:-1], device=x.device, dtype=torch.long)
        values = self.gains(((x - self.mean) / self.scale).clamp(-5, 5))[..., :limit]
        price = values.new_tensor(DEPTHS[1 : limit + 1]) * cost
        # Index zero is the unchanged draft. Ties favor the cheaper action.
        return F.pad(values - price, (1, 0)).argmax(-1)
