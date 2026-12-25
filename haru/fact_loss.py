"""Train on two versions of a fact with opposite correct answers."""

import torch
from torch.nn import functional as F

from haru.answer_scores import answer_tokens
from haru.v4_relations import encode_pair


def encode_fact(tokenizer, prompts, choices):
    """The first choice must fit the first story and the second choice the second story."""
    if len(prompts) != 2 or len(choices) != 2:
        raise ValueError("Expected two stories and two choices")
    rows = [(ids[:start], ids[start:]) for ids, start in encode_pair(tokenizer, prompts, choices)]
    if rows[0][0] == rows[2][0] or rows[0][1] == rows[1][1]:
        raise ValueError("Both the fact and the answer must change after tokenization")
    if any(rows[i][1] != rows[i + 2][1] for i in range(2)):
        raise ValueError("Each answer must have the same tokens in both stories")
    return rows


def fact_scores(model, pairs):
    """Give every answer equal weight, even when the tokenizer splits one into more pieces."""
    if any(len(pair) != 4 for pair in pairs):
        raise ValueError("Each fact needs two stories with two choices each")
    requests = [row for pair in pairs for row in pair]
    scores, _ = answer_tokens(model, requests, allow_crop=False)
    lengths = [len(answer) for _, answer in requests]
    return torch.stack([part.mean() for part in scores.split(lengths)]).view(-1, 2, 2)


def fact_losses(scores):
    """Return the correct answer loss and a separate penalty for preferring the other answer."""
    if scores.ndim != 3 or scores.shape[1:] != (2, 2) or not len(scores):
        raise ValueError("Expected a batch of two-by-two answer scores")
    correct = scores.diagonal(dim1=1, dim2=2)
    wrong = scores.flip(2).diagonal(dim1=1, dim2=2)
    return -correct.mean(), F.softplus(wrong - correct).mean()
