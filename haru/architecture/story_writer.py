"""Learn different ways to finish a story while keeping the dense vocabulary available."""

import torch
from torch import nn
from torch.nn import functional as F


class StoryWriter(nn.Module):
    """A recurrent residual on decoder logits, conditioned on the goal and writing plan."""

    def __init__(self, width, token_ids, channels=96, *, goal_only=False):
        super().__init__()
        if not token_ids or min(token_ids) < 0 or sorted(set(token_ids)) != list(token_ids):
            raise ValueError("Use sorted, distinct output token IDs")
        self.register_buffer("token_ids", torch.tensor(token_ids), persistent=False)
        self.goal_only = goal_only
        self.plan = nn.Embedding(2, 16)
        self.context = nn.Linear(2 * width, 48)
        self.input = nn.Linear(2 * width, 48)
        self.write = nn.GRU(112, channels, batch_first=True)
        self.output = nn.Linear(channels, len(token_ids), bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, hidden, previous, context, plan, state=None):
        """Use the last observed token and its decoder state to predict the next token."""
        if self.goal_only:
            # The dense logits still use the whole story. Keep that shortcut out of the plan.
            goal, question = context.chunk(2, -1)
            context = torch.cat((goal, torch.zeros_like(question)), -1)
            hidden = torch.zeros_like(hidden)
        x = self.input(torch.cat((hidden, previous), -1)).tanh()
        condition = torch.cat((self.context(context).tanh(), self.plan(plan)), 1)
        inputs = torch.cat((x, condition[:, None, :].expand(-1, x.size(1), -1)), -1)
        values, state = self.write(inputs, state)
        return self.output(values), state

    def combine(self, logits, delta):
        return logits.float().index_add(-1, self.token_ids, delta.float())

    def compress(self, logits):
        """Fold untouched logits into one log-sum-exp term for frozen-base training."""
        selected = logits.index_select(-1, self.token_ids)
        rest = logits.index_fill(-1, self.token_ids, -torch.inf).logsumexp(-1, keepdim=True)
        return torch.cat((selected, rest), -1)

    def loss(self, compressed, delta, targets, *, reduction="mean"):
        """Use reduction='none' to inspect each action, including stop and copy decisions."""
        real = targets != -100
        labels = targets[real]
        indices = torch.searchsorted(self.token_ids, labels)
        if (
            not len(labels)
            or (indices >= len(self.token_ids)).any()
            or not torch.equal(self.token_ids[indices], labels)
        ):
            raise ValueError("Every real target must have an output correction")
        logits = compressed[real] + F.pad(delta[real], (0, 1))
        return F.cross_entropy(logits, indices, reduction=reduction)


class EndingJudge(nn.Module):
    """Compare an ending with its context and the predicted actor independently of the plan."""

    def __init__(self, width, channels=32):
        super().__init__()
        self.request = nn.Linear(width * 2, channels, bias=False)
        self.ending = nn.Linear(width, channels, bias=False)
        self.actor = nn.Linear(1, 1, bias=False)

    def forward(self, context, endings, actor_prob):
        query = self.request(context)
        keys = self.ending(endings)
        agreement = (query[:, None, :] * keys).sum(-1) / query.size(-1) ** 0.5
        return agreement + self.actor(actor_prob.unsqueeze(-1)).squeeze(-1)
