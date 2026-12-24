"""Score tokenized continuations with no dependency on the evaluation harness."""

import torch


@torch.inference_mode()
def score_answers(model, requests, batch_size, *, reasoning=None):
    """Return the summed log probability and exact greedy match for each answer."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    context = min(512, model.cfg.context)
    reasoning = reasoning or {}
    device = next(model.parameters()).device
    results = [None] * len(requests)
    order = sorted(range(len(requests)), key=lambda i: len(requests[i][0]) + len(requests[i][1]))
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        rows = []
        spans = []
        for index in indices:
            prefix, answer = requests[index]
            if not prefix or not 0 < len(answer) <= context:
                raise ValueError("Need a nonempty prefix and an answer that fits the context")
            rows.append((prefix + answer)[-context - 1 :])
            end = len(rows[-1]) - 1
            spans.append(range(end - len(answer), end))
        width = max(map(len, rows))
        ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)
        # Project only hidden states that predict an answer token.
        row = torch.tensor([i for i, span in enumerate(spans) for _ in span], device=device)
        col = torch.tensor([t for span in spans for t in span], device=device)
        pred = model(ids[:, :-1], positions=(row, col), **reasoning)
        target = ids[row, col + 1]
        scores = pred.log_softmax(-1).gather(1, target[:, None]).flatten().cpu()
        matches = (pred.argmax(-1) == target).cpu()
        pos = 0
        for index, span in zip(indices, spans, strict=True):
            stop = pos + len(span)
            results[index] = (float(scores[pos:stop].sum()), bool(matches[pos:stop].all()))
            pos = stop
    return results
