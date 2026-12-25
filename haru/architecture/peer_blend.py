"""Compare six strengths of the same two-pass peer without reading the next token."""

import torch
from torch import nn

from .peer_gate import revise, statistics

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


def distance(stats):
    return (stats[..., 9] + stats[..., 10]).clamp_min(1e-4).sqrt()


def switch_features(stats, edits):
    common = stats[..., None, :11].expand(*edits.shape[:-1], 11)
    return torch.cat((common, edits), -1)


class Estimate(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.linear = nn.Linear(inputs, outputs)

    def forward(self, features):
        return self.linear(((features - self.mean) / self.scale).clamp(-5, 5))


class PeerBlend(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = Estimate(11, 1)
        self.switch = Estimate(15, 2)

    def select(self, stats, edits, curvature, top, *, policy="protected"):
        direction = self.gain(stats[..., :11]).squeeze(-1) * distance(stats) - stats[..., 9]
        # The training scale has a floor. Do not let it invent a gain for identical predictions.
        direction = direction.masked_fill((stats[..., 9] + stats[..., 10]) <= 0, 0)
        gains = direction.unsqueeze(-1) * edits[..., 0] - curvature
        same = top == top[..., :1]
        if policy == "free":
            return gains.argmax(-1)
        if policy == "locked":
            allowed = same
        else:
            penalty = {"protected": 1.25, "balanced": 1.0}[policy]
            fix, harm = self.switch(switch_features(stats, edits)).clamp(0, 1).unbind(-1)
            allowed = same | (fix > penalty * harm)
        return gains.masked_fill(~allowed, -torch.inf).argmax(-1)

    def forward(self, draft, advice, *, policy="protected"):
        features, _ = candidates(draft, advice)
        index = self.select(**features, policy=policy)
        return revise(draft, advice, features["stats"].new_tensor(STRENGTHS)[index])
