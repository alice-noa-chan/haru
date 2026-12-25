"""Learn which sentence describes the active request from pairs of short goals."""

import math
import re

import torch
from torch.nn import functional as F

from haru.goal_memory import contrast_terms


def sentences(text):
    return [part.strip() for part in re.split(r"[.!?。！？\n]+", text) if part.strip()]


class GoalFocus:
    def __init__(self, weights):
        if (
            not isinstance(weights, dict)
            or not weights
            or any(
                not isinstance(k, str) or not k or type(v) not in (int, float) or not math.isfinite(v)
                for k, v in weights.items()
            )
        ):
            raise ValueError("Use a nonempty map of fragments to finite scores")
        self.weights = weights

    @classmethod
    def fit(cls, pairs, steps=100):
        """Rank each current intention above its earlier alternative."""
        if not pairs or steps < 1:
            raise ValueError("Use pairs of sentences and a positive update count")
        examples = []
        for current, past in pairs:
            if len(sentences(current)) != 1 or len(sentences(past)) != 1:
                raise ValueError("Each side needs one sentence")
            a, b = contrast_terms(current), contrast_terms(past)
            if a == b:
                raise ValueError("The two sentences have no distinct features")
            examples.append((a, b))
        terms = sorted(set().union(*(a ^ b for a, b in examples)))
        difference = torch.tensor(
            [[int(t in a) - int(t in b) for t in terms] for a, b in examples], dtype=torch.float32
        )
        weights = torch.zeros(len(terms), requires_grad=True)
        optimizer = torch.optim.SGD([weights], lr=0.5)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = F.softplus(-(difference @ weights)).mean()
            loss.backward()
            optimizer.step()
        return cls(dict(zip(terms, weights.detach().tolist(), strict=True)))

    def select(self, text):
        parts = sentences(text)
        if len(parts) < 2:
            return text if parts else None
        scores = [math.fsum(self.weights.get(t, 0) for t in contrast_terms(part)) for part in parts]
        best = max(scores)
        if best <= 0 or scores.count(best) != 1:
            return None
        return parts[scores.index(best)]
