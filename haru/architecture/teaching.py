"""Train a peer to revise predictions while the dense model learns normally."""

import torch
from torch.nn import functional as F

from .peer import project, shared_prefix


def losses(scores, target):
    return F.cross_entropy(scores.flatten(0, 1), target.reshape(-1), reduction="none")


def correction_loss(draft, previous, current, *, focus):
    """Focus on places where the peer has yet to beat the better earlier prediction."""
    if not focus:
        return current.mean()
    # The target is visible only to the loss. Earlier predictions supply no gradient here.
    with torch.no_grad():
        goal = torch.minimum(draft, previous)
        weight = 1 + (current - goal).sigmoid() * 2
        weight = weight / weight.mean()
    return (weight * current).mean()


def training_loss(base, peer, batch, depth, *, focus=True):
    ids, target = batch[:, :-1], batch[:, 1:]
    anchor, rope = shared_prefix(base, ids)
    draft = losses(project(base, base.norm, base.blocks[-1](anchor, rope)), target)
    previous = draft.detach()
    for step, state in peer.passes(anchor, rope, depth):
        if focus and step * 2 == depth:
            with torch.no_grad():
                previous = losses(project(base, peer.norm, state), target)
    current = losses(project(base, peer.norm, state), target)
    auxiliary = correction_loss(draft, previous, current, focus=focus)
    return draft.mean() + 0.25 * auxiliary, draft.detach().mean(), current.detach().mean()
