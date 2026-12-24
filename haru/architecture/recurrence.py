"""Learn how much to trust the words that followed similar contexts."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from haru.architecture.vocabulary import states

SOURCES = ("lexical", "middle", "last", "both", "states")
LOOKBACK = {"none": 0, "low": 16, "medium": 64, "high": 128, "xhigh": None}


class Evidence(NamedTuple):
    features: torch.Tensor
    tokens: torch.Tensor
    visible: torch.Tensor
    draft: torch.Tensor

    def before(self, stop):
        """Keep candidates whose successor token occurs before the prompt boundary."""
        successors = torch.arange(1, self.tokens.size(1) + 1, device=self.tokens.device)
        return self._replace(visible=self.visible & (successors < stop))


def similarities(x, *, final_only=False):
    x = F.normalize(x.float(), dim=-1)
    query = x[:, -1:] if final_only else x
    return query @ x.transpose(1, 2)


def evidence(ids, rows, cols, logits, middle, last, *, limit=None):
    """At position t, a match at j may suggest token j+1 only when j < t."""
    draft = logits.float().log_softmax(-1)
    tokens = ids[rows, 1:]
    start = torch.arange(ids.size(1) - 1, device=ids.device)
    distance = cols[:, None] - start
    visible = distance > 0
    if limit is not None:
        visible = visible & (distance <= limit)
    peak = draft.amax(-1, keepdim=True)
    candidate = draft.gather(1, tokens)
    fields = [
        distance.clamp_min(1).float().log() / 4,
        peak.expand_as(candidate) / 4,
        candidate / 8,
        (candidate == peak).float(),
    ]
    match = visible
    for offset in range(4):
        past = ids[rows[:, None], (start - offset).clamp_min(0)]
        current = ids[rows, (cols - offset).clamp_min(0)]
        match = match & (start >= offset) & (past == current[:, None])
        fields.append(match.float())
    query = torch.zeros_like(cols) if middle.size(1) == 1 else cols
    fields.extend([middle[rows, query, :-1], last[rows, query, :-1]])
    return Evidence(torch.stack(fields, -1), tokens, visible, draft)


def observe(base, ids, positions=None, *, limit=None):
    last, middle = states(base, ids)
    final_only = (
        isinstance(positions, tuple)
        and len(positions) == 2
        and isinstance(positions[0], slice)
        and isinstance(positions[1], int)
        and positions[1] == -1
    )
    if final_only and limit is not None:
        # Keep three extra tokens for suffix matches at the oldest allowed position.
        tail = slice(-limit - 4, None)
        ids, last, middle = ids[:, tail], last[:, tail], middle[:, tail]
    rows, cols = torch.meshgrid(
        torch.arange(len(ids), device=ids.device), torch.arange(ids.size(1), device=ids.device), indexing="ij"
    )
    if positions is not None:
        rows, cols = rows[positions], cols[positions]
    logits = F.linear(last[rows, cols], base.embedding.weight)
    return evidence(
        ids,
        rows.flatten(),
        cols.flatten(),
        logits.reshape(-1, base.cfg.vocab),
        similarities(middle, final_only=final_only),
        similarities(last, final_only=final_only),
        limit=limit,
    ), logits.shape


class ContextReview(nn.Module):
    def __init__(self, source):
        super().__init__()
        if source not in SOURCES:
            raise ValueError("Unknown review source")
        self.source = source
        mask = (
            [1] * 4
            + [int(source != "states")] * 4
            + [int(source in ("middle", "both", "states")), int(source in ("last", "both", "states"))]
        )
        self.register_buffer("mask", torch.tensor(mask), persistent=False)
        self.score = nn.Sequential(nn.Linear(10, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.constant_(self.score[-1].bias, -7)

    def weights(self, seen):
        scores = self.score(seen.features * self.mask).squeeze(-1).float()
        # The first choice keeps the entire draft distribution.
        scores = scores.masked_fill(~seen.visible, -torch.inf)
        return F.pad(scores, (1, 0), value=0).softmax(-1)

    def forward(self, seen):
        weights = self.weights(seen)
        return (seen.draft.exp() * weights[:, :1]).scatter_add(1, seen.tokens, weights[:, 1:])


def target_probability(seen, weights, target):
    """Compute the same mixture for one target per query without another vocabulary projection."""
    draft = seen.draft.gather(1, target[:, None]).squeeze(1).exp()
    copied = (weights[:, 1:] * (seen.tokens == target[:, None])).sum(1)
    return weights[:, 0] * draft + copied


class ContextDecoder(nn.Module):
    """Keep the full dense context and limit how far the reviewer can look back."""

    def __init__(self, base, head, *, parameter_limit=20_000_000):
        super().__init__()
        self.base, self.head, self.cfg = base, head, base.cfg
        if self.cfg.mode != "dense" or self.cfg.value_residual:
            raise ValueError("Context review needs the plain dense decoder")
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError("Context review would exceed the parameter budget")

    def forward(self, ids, *, positions=None, effort="none", generated=0):
        if generated < 0:
            raise ValueError("Generated token count must be nonnegative")
        limit = LOOKBACK[effort]
        if limit == 0 or generated >= ids.size(1) - 1:
            return self.base(ids, positions=positions)
        seen, shape = observe(self.base, ids, positions, limit=limit)
        if generated:
            # Count from the end because the oldest context may have rolled out.
            seen = seen.before(seen.tokens.size(1) + 1 - generated)
        return self.head(seen).clamp_min(1e-30).log().view(shape)
