"""Score tokenized continuations with no dependency on the evaluation harness."""

import torch


def answer_tokens(model, requests, *, reasoning=None, allow_crop=True):
    """Return log probabilities and greedy matches in request order, with gradients when enabled."""
    if not requests:
        raise ValueError("Expected at least one answer")
    context = min(512, model.cfg.context)
    device = next(model.parameters()).device
    rows = []
    spans = []
    for prefix, answer in requests:
        if not prefix or not 0 < len(answer) <= context:
            raise ValueError("Need a nonempty prefix and an answer that fits the context")
        if not allow_crop and len(prefix) + len(answer) > context + 1:
            raise ValueError("The whole fact and answer must fit the context")
        rows.append((prefix + answer)[-context - 1 :])
        end = len(rows[-1]) - 1
        spans.append(range(end - len(answer), end))
    width = max(map(len, rows))
    ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)
    # Project only hidden states that predict an answer token.
    row = torch.tensor([i for i, span in enumerate(spans) for _ in span], device=device)
    col = torch.tensor([t for span in spans for t in span], device=device)
    pred = model(ids[:, :-1], positions=(row, col), **(reasoning or {}))
    target = ids[row, col + 1]
    scores = pred.log_softmax(-1).gather(1, target[:, None]).flatten()
    return scores, pred.argmax(-1) == target


@torch.inference_mode()
def score_answers(model, requests, batch_size, *, reasoning=None):
    """Return the summed log probability and exact greedy match for each answer."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    results = [None] * len(requests)
    order = sorted(range(len(requests)), key=lambda i: len(requests[i][0]) + len(requests[i][1]))
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        batch = [requests[i] for i in indices]
        scores, matches = answer_tokens(model, batch, reasoning=reasoning)
        scores, matches = scores.cpu(), matches.cpu()
        pos = 0
        for index in indices:
            stop = pos + len(requests[index][1])
            results[index] = (float(scores[pos:stop].sum()), bool(matches[pos:stop].all()))
            pos = stop
    return results
