"""Sample several story continuations and compare their scores under two goals."""

import math

import torch

from haru.answer_scores import score_answers
from haru.context_generation import repeats
from haru.utf8_sampling import BYTES_NEEDED


def nucleus(logits, temperature, top_p, generator):
    """Keep the smallest high-probability set whose mass reaches top_p."""
    if not math.isfinite(temperature) or temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("Use a positive temperature and a probability in (0, 1]")
    values, order = logits.float().sort(descending=True)
    probs = (values / temperature).softmax(-1)
    kept = probs.masked_fill(probs.cumsum(-1) - probs >= top_p, 0)
    draw = torch.multinomial(kept, 1, generator=generator)
    return order.gather(1, draw).flatten()


@torch.inference_mode()
def propose(model, prefix, pad, eos, *, attempts, steps, seed, temperature=0.85, top_p=0.9, transitions=None):
    """Generate independent continuations in parallel, ending each at its first EOS."""
    if model.training or not model.cacheable:
        raise ValueError("Use a dense model in evaluation mode")
    if not prefix or pad in prefix or eos in prefix or pad == eos or None in (pad, eos):
        raise ValueError("Use a nonempty prompt without reserved tokens")
    if min(attempts, steps) < 1 or len(prefix) + steps - 1 > min(model.cfg.context, 512):
        raise ValueError("Use positive budgets that fit the complete prompt and answer")
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    cache = model.new_cache()
    ids = torch.tensor([prefix] * attempts, device=device)
    ended = torch.zeros(attempts, dtype=torch.bool, device=device)
    if transitions is not None:
        transitions = transitions.to(device)
        byte_counts = torch.tensor(BYTES_NEEDED, device=device)
        states = torch.zeros(attempts, dtype=torch.long, device=device)
    columns = []
    for step in range(steps):
        logits = cache.step(ids)
        logits[:, pad] = -torch.inf
        if transitions is not None:
            next_states = transitions[states]
            # Reserve enough positions to finish with one fallback byte per step.
            remaining = steps - step - 1
            needed = byte_counts[next_states.clamp_min(0)]
            logits.masked_fill_((next_states < 0) | (needed > remaining), -torch.inf)
            logits[states != 0, eos] = -torch.inf
        tokens = nucleus(logits, temperature, top_p, rng).masked_fill(ended, eos)
        if transitions is not None:
            states = next_states.gather(1, tokens[:, None]).flatten()
        columns.append(tokens)
        ended |= tokens == eos
        if ended.all():
            break
        ids = tokens[:, None]
    rows = torch.stack(columns, 1).tolist()
    return [row[: row.index(eos)] if eos in row else row for row in rows]


def compare(model, tokenizer, prompts, endings):
    """Score the same ending under the intended goal and an alternative goal."""
    if len(prompts) != 2 or prompts[0] == prompts[1] or not endings:
        raise ValueError("Compare two different prompts and at least one attempt")
    prefixes = [tokenizer.encode(prompt).ids for prompt in prompts]
    if min(map(len, prefixes)) == 0 or max(map(len, prefixes)) + max(map(len, endings)) - 1 > min(
        model.cfg.context, 512
    ):
        raise ValueError("Both prompts and every ending must fit without cropping")
    requests = [(prefix, row) for row in endings if row for prefix in prefixes]
    scores = iter(score_answers(model, requests, 4))
    records = []
    for row in endings:
        text = tokenizer.decode(row)
        repeated, total = repeats(row)
        item = dict(text=text, tokens=len(row), repeated=repeated, four_grams=total)
        if row:
            target, other = [next(scores)[0] / len(row) for _ in prefixes]
            item.update(mean_logp=target, goal_margin=target - other)
        records.append(item)
    # Broken byte sequences and empty strings cannot make a readable suggestion.
    eligible = [i for i, r in enumerate(records) if r["text"].strip() and "\ufffd" not in r["text"]]
    picks = {key: max(eligible, key=lambda i: records[i][key], default=None) for key in ("mean_logp", "goal_margin")}
    return dict(attempts=records, eligible=len(eligible), picks=picks)
