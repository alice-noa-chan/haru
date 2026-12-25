"""Check the update cursor and optimizer buffers before loading a recovery file."""

import math

import torch


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def check_progress(state, updates):
    completed = state.get("completed")
    if type(completed) is not int or not 0 < completed < updates:
        raise ValueError("Resume needs an intermediate update from this schedule")
    history = state.get("history")
    if not isinstance(history, list) or not history or not nonnegative(state.get("initial")):
        raise ValueError("Resume needs the initial loss and checkpoint history")
    previous, elapsed = 0, 0.0
    for row in history:
        if not isinstance(row, dict):
            raise ValueError("Invalid checkpoint history row")
        step, seconds = row.get("updates"), row.get("seconds")
        if type(step) is not int or step <= previous or not nonnegative(seconds) or seconds < elapsed:
            raise ValueError("Checkpoint history is out of order")
        if not nonnegative(row.get("nll")):
            raise ValueError("Invalid checkpoint validation loss")
        previous, elapsed = step, seconds
    if previous != completed or not nonnegative(state.get("elapsed")) or elapsed != state["elapsed"]:
        raise ValueError("Checkpoint history and resume position disagree")


def check_dense_optimizers(state, optimizers):
    """Dense updates use every parameter. Missing moments would silently reset its optimizer."""
    saved = state.get("optimizers")
    if not isinstance(saved, list) or len(saved) != len(optimizers):
        raise ValueError("Missing optimizer in dense checkpoint")
    for (optimizer, _), snapshot in zip(optimizers, saved, strict=True):
        expected = optimizer.state_dict()["param_groups"]
        groups = snapshot.get("param_groups", [])
        buffers = snapshot.get("state", {})
        if (
            len(groups) != 1
            or groups[0].get("params") != expected[0]["params"]
            or set(buffers) != set(expected[0]["params"])
        ):
            raise ValueError("Dense optimizer parameters are missing or out of order")
        adam = isinstance(optimizer, torch.optim.AdamW)
        keys = ("exp_avg", "exp_avg_sq") if adam else ("momentum_buffer",)
        for key, parameter in zip(groups[0]["params"], optimizer.param_groups[0]["params"], strict=True):
            slot = buffers[key]
            if adam:
                step = slot.get("step")
                if not torch.is_tensor(step) or step.numel() != 1 or step.item() != state["completed"]:
                    raise ValueError("Adam step and resume position disagree")
            for name in keys:
                value = slot.get(name)
                if not torch.is_tensor(value) or value.shape != parameter.shape or value.dtype != parameter.dtype:
                    raise ValueError(f"Invalid dense optimizer buffer {name}")
