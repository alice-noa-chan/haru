"""Choose a peer depth from the dense prediction before computing advice."""

import torch
from torch import nn
from torch.nn import functional as F

from .peer import project, shared_prefix
from .peer_gate import choices, revise, statistics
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


class RoutedPeer(nn.Module):
    """Generate one prediction per prefix and run only the selected peer blocks."""

    def __init__(self, decoder, router):
        super().__init__()
        self.decoder = decoder
        self.router = router
        self.cfg = decoder.cfg
        if sum(p.numel() for p in self.parameters()) >= 20_000_000:
            raise ValueError("The routed peer exceeds the Sora parameter limit")

    def forward(self, ids, *, positions, effort="none"):
        if positions != (slice(None), -1):
            raise ValueError("Use one final position per prefix for routed generation")
        if effort == "none":
            return self.decoder.base(ids, positions=positions)
        base = self.decoder.base
        anchor, rope = shared_prefix(base, ids)
        final = base.blocks[-1](anchor, rope)
        draft = project(base, base.norm, final, positions)
        inputs = features(ids[:, -1], anchor[:, -1], final[:, -1], draft)
        route = self.router(inputs, effort)

        def review(prefix, logits, depth):
            advice = self.decoder.peer.predict(base, prefix, rope, depth, positions)
            amount = choices(self.decoder.gate(statistics(logits, advice, depth)))
            return revise(logits, advice, amount)

        if len(ids) == 1:
            depth = DEPTHS[route.item()]
            return review(anchor, draft, depth) if depth else draft
        result = draft.float().clone()
        for i in route.unique().tolist():
            if i:
                mask = route == i
                result[mask] = review(anchor[mask], draft[mask], DEPTHS[i])
        return result
