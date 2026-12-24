"""Choose a training-only vocabulary correction before each update."""

import math

POLICIES = ("dense", "constant", "linear", "cosine", "early", "late", "detached", "final", "strong", "weak")


def strength(policy, step, steps):
    """Use a zero-based step. The primary cosine schedule ends at exactly zero."""
    if policy not in POLICIES or steps < 2 or not 0 <= step < steps:
        raise ValueError("Choose a known schedule and a step inside a run of at least two updates")
    progress = step / (steps - 1)
    if policy == "dense":
        return 0.0
    if policy == "linear":
        return 0.25 * (1 - progress)
    if policy == "cosine":
        return 0.125 * (1 + math.cos(math.pi * progress))
    if policy == "early":
        return 0.25 if 2 * step < steps else 0.0
    if policy == "late":
        return 0.0 if 2 * step < steps else 0.25
    if policy == "strong":
        return 0.5
    if policy == "weak":
        return 0.125
    return 0.25
