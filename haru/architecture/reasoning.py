"""Optional recurrent reasoning on top of an intact dense decoder."""

from typing import NamedTuple

import torch
from torch import nn

from .hunsu import Hunsu

EFFORTS = {"none": 0, "low": 1, "medium": 2, "high": 4, "xhigh": 8}
PATHS = ("loop", "hunsu", "hybrid")


class ReviewOutput(NamedTuple):
    logits: torch.Tensor
    before: torch.Tensor
    candidate: torch.Tensor
    gate_logits: torch.Tensor
    steps: torch.Tensor


class ReasoningDecoder(nn.Module):
    def __init__(self, base, *, parameter_limit=20_000_000):
        super().__init__()
        self.cfg = c = base.cfg
        if c.mode != "dense" or c.value_residual:
            raise ValueError("Start from a plain dense checkpoint")
        self.base = base
        self.hunsu = Hunsu(c)
        self.phase = nn.Parameter(torch.empty(max(EFFORTS.values()), c.width))
        nn.init.normal_(self.phase, std=0.002)
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError("The reasoning model exceeds the profile budget")

    def forward(self, ids, *, effort="none", path="hybrid", adaptive=False, positions=None, inspect=False):
        if effort not in EFFORTS or path not in PATHS:
            raise ValueError("Unknown reasoning effort or path")
        if effort == "none":
            if inspect:
                raise ValueError("Select a positive effort to inspect a correction")
            return self.base(ids, positions=positions)
        if adaptive and self.training:
            raise ValueError("Use adaptive stopping only at inference")
        if inspect and adaptive:
            raise ValueError("Compare draft and candidate at a fixed depth")

        anchor, state, rope = self.draft_state(ids)
        for state, before, delta, gate in self.refinements(anchor, state, rope, EFFORTS[effort], path, adaptive):
            pass
        logits = self.base.readout(state, rope, positions)
        if not inspect:
            return logits
        with torch.no_grad():
            draft = self.base.readout(before, rope, positions)
        forced = self.base.readout(before + delta, rope, positions)
        steps = torch.full_like(ids, EFFORTS[effort])
        if positions is not None:
            gate, steps = gate[positions], steps[positions]
        return ReviewOutput(logits, draft, forced, gate, steps)

    def draft_state(self, ids):
        anchor, rope = self.base.embed(ids)
        for block in self.base.blocks[:-3]:
            anchor = block(anchor, rope)
        return anchor, self.base.blocks[-3](anchor, rope), rope

    def refinements(self, anchor, state, rope, steps, path="hybrid", adaptive=False, limits=None, caches=None):
        """Expose the same tied passes for fixed budgets and learned per-token limits."""
        shared = self.base.blocks[-3]
        evidence = self.hunsu.project(anchor) if path != "loop" else None
        opinion = None
        active = torch.ones(state.shape[:-1], device=state.device, dtype=torch.bool)
        for index in range(steps):
            if limits is not None:
                active = limits > index
                if not active.any():
                    break
            phase = self.phase[index]
            before = state
            proposal = state
            shared_cache, review_cache = (None, None) if caches is None else caches[index]
            if path != "hunsu":
                proposal = shared(state + phase, rope, cache=shared_cache)
            if evidence is not None:
                # The first review sees the same evidence as the dense block, never its answer.
                source = evidence + self.hunsu.project(phase)
                if opinion is not None:
                    source = 0.5 * (source + opinion)
                next_opinion = self.hunsu.review(source, rope, cache=review_cache)
                if (adaptive or limits is not None) and opinion is not None:
                    next_opinion = torch.where(active.unsqueeze(-1), next_opinion, opinion)
                opinion = next_opinion
            delta, gate = self.hunsu.compare(state, proposal, opinion)
            if adaptive:
                # Freeze each position independently. A future token cannot extend a prefix.
                active = active & (gate > 0)
            strength = gate.sigmoid() * active
            state = before + strength.unsqueeze(-1).to(before.dtype) * delta
            yield state, before, delta, gate
            if adaptive and not active.any():
                break
