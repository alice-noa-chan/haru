"""Compare six strengths of the same two-pass peer without reading the next token."""

import torch

from .peer_gate import statistics

STRENGTHS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def candidates(draft, advice):
    """Keep small per-token summaries. Never stack six full vocabularies."""
    draft, advice = draft.float(), advice.float()
    stats = statistics(draft, advice, 2)
    top, margin, normalizers = [], [], []
    for weight in STRENGTHS:
        scores = torch.lerp(draft, advice, weight)
        top.append(scores.argmax(-1))
        pair = scores.topk(2).values
        margin.append(pair[..., 0] - pair[..., 1])
        normalizers.append(scores.logsumexp(-1))
    top = torch.stack(top, -1)
    log_z = torch.stack(normalizers, -1)
    weights = draft.new_tensor(STRENGTHS).expand_as(log_z)
    curvature = log_z - torch.lerp(log_z[..., :1], log_z[..., -1:], weights)
    a, b = draft.gather(-1, top), advice.gather(-1, top)
    edits = torch.stack((weights, torch.stack(margin, -1), a - a[..., :1], b - b[..., -1:]), -1)
    return dict(stats=stats, edits=edits, curvature=curvature, top=top), log_z
