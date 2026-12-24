"""Decide whether to keep an edit or ask the same reviewer to refine it."""

import torch
from torch import nn

from .candidates import correction, extract
from .reasoning import EFFORTS
from .stopping import StopRule

DEPTHS = (1, 2, 4, 8)


def refresh(values, fields, change):
    """Update the draft statistics while keeping each token in its original column."""
    scores = values + change
    best, winner = scores.max(1, keepdim=True)
    rank = scores.argsort(descending=True).argsort().float() / (scores.size(1) - 1)
    entropy_delta = (values.exp() * values - scores.exp() * scores).sum(1, keepdim=True)
    current = fields.clone()
    current[..., 0] = rank
    current[..., 1] = scores / 8
    current[..., 2] = best / 4
    current[..., 3] = (scores - best) / 4
    current[..., 4] += entropy_delta / 8
    # Earlier layer scores are stored relative to the original draft winner.
    layers = fields[..., 13:]
    current[..., 13:] = (layers - layers.gather(1, winner[..., None].expand(-1, -1, 3))).clamp(-5, 5)
    return current


def advance(head, values, fields, change, start, stop):
    for step in range(start + 1, stop + 1):
        current = fields if step == 1 else refresh(values, fields, change)
        # This head scores each candidate independently, so its column order can stay fixed.
        delta = 2 * head.edit(current * head.mask).squeeze(-1).tanh()
        change = correction(values, change + delta / step)
    return change


def signals(values, fields, change):
    """Describe the proposed move using only information available at prediction time."""
    mass = values.exp()
    after = (values + change).exp()
    seen = (fields[..., 5] > 0) | (fields[..., 9] > 0)
    shift = after - mass
    agreement = fields[..., 13:].mean(-1)
    return torch.stack(
        (
            mass[:, 0],
            mass.sum(1),
            fields[:, 0, 4],
            values[:, 0] - values[:, 1],
            change[:, 0],
            (mass * change).sum(1),
            shift.abs().sum(1),
            (shift * seen).sum(1),
            (shift * fields[..., 7]).sum(1),
            (shift * fields[..., 11]).sum(1),
            (shift * agreement).sum(1),
            (after.argmax(1) != 0).float(),
        ),
        1,
    )


class ValueReview(nn.Module):
    def __init__(self, head):
        super().__init__()
        if head.source != "combined":
            raise ValueError("Value review requires the combined candidate head")
        self.head = head
        self.rules = nn.ModuleDict({str(n): StopRule() for n in DEPTHS})

    def forward(self, values, fields, limit):
        if limit not in DEPTHS:
            raise ValueError("Choose one, two, four or eight passes")
        active = torch.arange(len(values), device=values.device)
        result = torch.zeros_like(values)
        best = values.new_zeros(len(values))
        used = torch.zeros_like(active)
        change = torch.zeros_like(values)
        start = 0
        for depth in DEPTHS:
            x, f = values[active], fields[active]
            change = advance(self.head, x, f, change, start, depth)
            now, later = self.rules[str(depth)](signals(x, f, change)).unbind(1)
            improve = now > best[active]
            result[active[improve]] = change[improve]
            best[active] = torch.maximum(now, best[active])
            used[active] = depth
            if depth == limit:
                break
            more = later > best[active]
            active, change = active[more], change[more]
            if active.numel() == 0:
                break
            start = depth
        return result, used


class ValueDecoder(nn.Module):
    def __init__(self, base, review, *, parameter_limit=20_000_000):
        super().__init__()
        self.base, self.review, self.cfg = base, review, base.cfg
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError("Value review exceeds the parameter budget")

    def forward(self, ids, *, positions=None, effort="none", inspect=False):
        limit = EFFORTS[effort]
        if limit == 0:
            logits = self.base(ids, positions=positions)
            return (logits, torch.zeros_like(logits[..., 0], dtype=torch.long)) if inspect else logits
        logits, tokens, values, fields = extract(self.base, ids, positions)
        change, used = self.review(values, fields, limit)
        out = logits.reshape(-1, self.cfg.vocab).scatter_add(1, tokens, change).view_as(logits)
        return (out, used.view(logits.shape[:-1])) if inspect else out
