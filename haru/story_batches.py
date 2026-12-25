"""Preserve the loss of a story update across variable-width microbatches."""

from contextlib import nullcontext

import numpy as np
import torch
from torch.nn import functional as F

METHODS = ("fixed", "select", "sorted")


def aligned_width(longest, limit):
    """Round a batch to eight target positions without exceeding the stored width."""
    return min(limit, 8 * ((int(longest) + 7) // 8))


def trim_right(rows, lengths):
    """Drop only shared right padding and preserve validation order."""
    width = aligned_width(max(lengths), rows.shape[1] - 1)
    if np.any(rows[:, width + 1 :]):
        raise ValueError("Cannot trim a real prediction target")
    return rows[:, : width + 1]


def chunks(rows, micro, method):
    if method not in METHODS or micro < 1:
        raise ValueError("Unknown method or invalid microbatch size")
    lengths = (rows[:, 1:] != 0).sum(1)
    if not lengths.all() or not np.array_equal(rows[:, 1:] != 0, np.arange(rows.shape[1] - 1) < lengths[:, None]):
        raise ValueError("Use nonempty right-padded stories")
    if method == "sorted":
        order = np.argsort(lengths, kind="stable")
        lengths = lengths[order]
        rows = rows[order]
    for start in range(0, len(rows), micro):
        stop = start + micro
        width = rows.shape[1] - 1
        if method == "sorted":
            width = aligned_width(lengths[start:stop].max(), width)
        yield rows[start:stop, : width + 1]


def backward(model, rows, micro, method, *, scaler=None, dtype=None, loss_chunk=0):
    model.zero_grad(set_to_none=True)
    total = int(np.count_nonzero(rows[:, 1:]))
    device = next(model.parameters()).device
    loss = torch.zeros((), device=device)
    for chunk in chunks(rows, micro, method):
        batch = torch.as_tensor(chunk.astype(np.int64), device=device)
        labels = batch[:, 1:]
        with torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else nullcontext():
            if loss_chunk:
                value = model.token_losses(batch[:, :-1], labels, pad=0, chunk=loss_chunk).sum() / total
            else:
                if method == "fixed":
                    logits = model(batch[:, :-1]).flatten(0, 1)
                    targets = labels.flatten()
                else:
                    mask = labels != 0
                    logits = model(batch[:, :-1], positions=mask)
                    targets = labels[mask]
                value = F.cross_entropy(logits, targets, ignore_index=0, reduction="sum") / total
        if scaler is None:
            value.backward()
        else:
            scaler.scale(value).backward()
        loss += value.detach()
    return loss
