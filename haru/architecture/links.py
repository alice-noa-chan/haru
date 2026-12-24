"""A causal reviewer that follows learned token links in a visible prefix."""

import torch
from torch import nn
from torch.nn import functional as F

from .reasoning import EFFORTS


class LinkReader(nn.Module):
    """Predict local source offsets and starting points independently of the draft."""

    def __init__(self, vocab, span=12, width=32):
        super().__init__()
        self.span = span
        self.vocab = vocab
        self.words = nn.Embedding(vocab, width)
        self.local = nn.Sequential(nn.Conv1d(width, 96, span + 1), nn.SiLU(), nn.Conv1d(96, 2 * (span + 1), 1))

    def forward(self, ids):
        x = self.words(ids).transpose(1, 2)
        scores = self.local(F.pad(x, (self.span, 0))).transpose(1, 2).float()
        # Zero means that no earlier token has the requested role.
        invalid = torch.arange(self.span + 1, device=ids.device) > torch.arange(ids.size(1), device=ids.device)[:, None]
        return tuple(part.masked_fill(invalid, -torch.inf) for part in scores.chunk(2, -1))


class SpanReader(nn.Module):
    """Share the same source detector across all distances in the window."""

    def __init__(self, vocab, span=12, width=32):
        super().__init__()
        self.vocab = vocab
        self.span = span
        self.words = nn.Embedding(vocab, width)
        self.source = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 2))
        self.end = nn.Sequential(nn.Conv1d(width, 96, 7), nn.SiLU(), nn.Conv1d(96, 2, 1))

    def forward(self, ids):
        x = self.words(ids)
        # The token immediately before a node often identifies its role.
        marker = self.source(F.pad(x[:, :-1], (0, 0, 1, 0))).float()
        end = self.end(F.pad(x.transpose(1, 2), (6, 0))).transpose(1, 2).float()
        distances = torch.arange(1, self.span + 1, device=ids.device)
        indices = torch.arange(ids.size(1), device=ids.device)[:, None] - distances
        # Prefer the closest marker of the right type, including unseen distances.
        raw = marker[:, indices.clamp_min(0)] - 1.5 * distances[:, None]
        weights = raw.masked_fill((indices < 0).unsqueeze(-1), -1e4).log_softmax(2)
        nonzero = (end.unsqueeze(2) + weights).masked_fill((indices < 0).unsqueeze(-1), -torch.inf)
        return torch.cat((torch.zeros_like(end.unsqueeze(2)), nonzero), 2).unbind(-1)


def make_reader(vocab, kind):
    if kind == "span":
        return SpanReader(vocab)
    if kind == "offset":
        return LinkReader(vocab)
    raise ValueError("Unknown link reader type")


def follow(ids, last, links, start, vocab, passes):
    """Move probability along directed links, collecting only finished paths."""
    batch, length = ids.shape
    span = links.size(-1) - 1
    pos = torch.arange(length, device=ids.device)
    src = pos[:, None] - torch.arange(1, span + 1, device=ids.device)
    keys = ids[:, src.clamp_min(0)]
    valid = (src >= 0) & (pos[None, :, None] <= last[:, None, None])
    weights = (links.softmax(-1)[:, :, 1:] * valid).flatten(1)
    blank = weights.new_zeros(batch, vocab)
    outgoing = blank.scatter_add(1, keys.flatten(1), weights)
    # Multiple facts can name the same source. Divide its mass among them.
    weights = weights / outgoing.clamp_min(1).gather(1, keys.flatten(1))
    rows = torch.arange(batch, device=ids.device)
    query = start[rows, last].softmax(-1)[:, 1:] * (src[last] >= 0)
    active = blank.scatter_add(1, keys[rows, last], query)
    finished = blank
    terminal = (1 - outgoing).clamp_min(0)
    for _ in range(passes):
        sent = active.gather(1, keys.flatten(1)) * weights
        received = sent.view(batch, length, span).sum(-1)
        active = blank.scatter_add(1, ids, received)
        finished = finished + active * terminal
        yield active, finished


def combine(draft, finished):
    """Accept a completed path only when it outweighs both uncertainty and the draft."""
    base = draft.float().softmax(-1)
    confidence = finished.amax(-1, keepdim=True)
    accept = confidence > base.amax(-1, keepdim=True).clamp_min(0.5)
    mass = finished.sum(-1, keepdim=True).clamp(max=1)
    mixed = finished + (1 - mass) * base
    logits = mixed.clamp_min(1e-30).log() + draft.float().logsumexp(-1, keepdim=True)
    return torch.where(accept, logits.to(draft.dtype), draft)


class LinkDecoder(nn.Module):
    def __init__(self, base, *, parameter_limit=20_000_000, kind="offset"):
        super().__init__()
        self.base = base
        self.cfg = base.cfg
        self.reader = make_reader(self.cfg.vocab, kind)
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError("The link reviewer exceeds the parameter limit")

    def forward(self, ids, *, effort="none", positions=None):
        passes = EFFORTS[effort]
        draft = self.base(ids, positions=positions)
        if passes == 0:
            return draft
        links, start = self.reader(ids)
        rows, cols = torch.meshgrid(
            torch.arange(len(ids), device=ids.device), torch.arange(ids.size(1), device=ids.device), indexing="ij"
        )
        if positions is not None:
            rows, cols = rows[positions], cols[positions]
        rows, cols = rows.flatten(), cols.flatten()
        # A request with at most half its mass on real tokens can never pass the gate.
        chosen = (start[rows, cols].softmax(-1)[:, 0] < 0.5).nonzero().flatten()
        if not len(chosen):
            return draft
        result = draft.reshape(-1, self.cfg.vocab).clone()
        for batch in chosen.split(64):
            r, c = rows[batch], cols[batch]
            for _, finished in follow(ids[r], c, links[r], start[r], self.cfg.vocab, passes):
                pass
            result[batch] = combine(result[batch], finished)
        return result.view_as(draft)
