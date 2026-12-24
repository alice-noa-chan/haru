"""Train the early dense blocks with a second prediction on the same text."""

import torch
from torch.nn import functional as F

ARMS = ("early", "revisit", "future")
DEPTH = 7
WEIGHT = 0.1


def forward_states(base, ids, *, revisit=False, inject=False):
    """Keep the usual dense path unless the caller explicitly tests injection."""
    if base.cfg.mode != "dense" or base.cfg.value_residual or len(base.blocks) <= DEPTH:
        raise ValueError("Use a plain dense decoder with blocks after block seven")
    if inject and not revisit:
        raise ValueError("Injection needs the second pass")
    x, rope = base.embed(ids)
    for depth, block in enumerate(base.blocks, 1):
        before = x
        x = block(x, rope)
        if depth == DEPTH:
            early = x
            if revisit:
                # Reestimate the residual at the first output. Anchor it at the original input.
                residual = block(x, rope) - x
                early = torch.lerp(x, before + residual, 0.25)
                if inject:
                    x = early
    return x, early


def early_logits(base, state):
    # The extra loss trains the input path without a direct update to the shared output weights.
    hidden = F.rms_norm(state, base.norm.normalized_shape, base.norm.weight.detach(), base.norm.eps)
    return F.linear(hidden, base.embedding.weight.detach())


def objective(base, rows, arm):
    if arm not in ARMS or rows.size(1) < 3:
        raise ValueError("Choose an auxiliary objective and at least three tokens")
    final, early = forward_states(base, rows[:, :-1], revisit=arm == "revisit")
    logits = F.linear(base.norm(final), base.embedding.weight)
    main = F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten())
    # All auxiliary paths see the same labels. The future path reads one fewer token.
    source = early[:, :-1] if arm == "future" else early[:, 1:]
    auxiliary = F.cross_entropy(early_logits(base, source).flatten(0, 1), rows[:, 2:].flatten())
    return main, auxiliary
