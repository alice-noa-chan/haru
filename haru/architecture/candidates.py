"""Compare short and long context evidence for the draft's leading tokens."""

import torch
from torch import nn
from torch.nn import functional as F

COUNT = 16
SOURCES = ("draft", "near", "far", "split", "layers", "combined")


def context_fields(ids, rows, cols, candidates, similarity, *, near):
    # A match at j can suggest the token at j+1 only after it has appeared.
    offsets = cols[:, None] - torch.arange(ids.size(1), device=ids.device)
    visible = (offsets >= 0) & (offsets < 16 if near else offsets >= 16)
    same = (ids[rows, None, :] == candidates[:, :, None]) & visible[:, None, :]
    counts = same.sum(-1).float().log1p()
    recency = (same / (offsets.clamp_min(0) + 1).sqrt()[:, None, :]).amax(-1)
    previous = F.pad(ids[rows, :-1], (1, 0), value=-1)
    matched = (same & (previous == ids[rows, cols, None])[:, None, :]).any(-1).float()
    alignment = similarity[:, None, :].masked_fill(~same, -1).amax(-1)
    return counts, recency, matched, alignment


def read_layers(base, ids, positions=None):
    if base.cfg.mode != "dense" or base.cfg.value_residual:
        raise ValueError("Use a plain dense decoder")
    x, rope = base.embed(ids)
    traces = []
    for depth, block in enumerate(base.blocks, 1):
        x = block(x, rope)
        if depth in (4, 7, 10):
            traces.append(x if positions is None else x[positions])
    if len(base.blocks) != 11:
        raise ValueError("The candidate comparison uses the eleven-block Sora pilot")
    final = base.norm(x if positions is None else x[positions])
    logits = F.linear(final, base.embedding.weight).float()
    return x, logits, traces


def extract(base, ids, positions=None, *, count=COUNT):
    if count not in (16, 32) or count > base.cfg.vocab:
        raise ValueError("Choose 16 or 32 candidates within the vocabulary")
    hidden, logits, traces = read_layers(base, ids, positions)
    rows, cols = torch.meshgrid(
        torch.arange(len(ids), device=ids.device), torch.arange(ids.size(1), device=ids.device), indexing="ij"
    )
    if positions is not None:
        rows, cols = rows[positions], cols[positions]
    rows, cols = rows.flatten(), cols.flatten()
    draft = logits.reshape(-1, base.cfg.vocab).log_softmax(-1)
    values, tokens = draft.topk(count)
    peak = values[:, :1].expand_as(values)
    entropy = -(draft.exp() * draft).sum(-1, keepdim=True).expand_as(values)
    rank = torch.arange(count, device=ids.device).float().expand_as(values) / (count - 1)
    fields = [rank, values / 8, peak / 4, (values - peak) / 4, entropy / 8]
    states = F.normalize(hidden.float(), dim=-1)
    # Align each candidate occurrence with the context just before it.
    if positions is not None and rows.numel() <= len(ids):
        sim = (states[rows, cols, None, :] * states[rows, :, :]).sum(-1)
    else:
        sim = (states @ states.transpose(1, 2))[rows, cols]
    sim = F.pad(sim[:, :-1], (1, 0), value=-1)
    for near in (True, False):
        fields.extend(context_fields(ids, rows, cols, tokens, sim, near=near))
    # Compare each earlier layer's support for the candidate with its support for the draft winner.
    embeddings = base.embedding.weight[tokens].float()
    for x in traces:
        state = base.norm(x.reshape(-1, base.cfg.width)).float()
        score = (embeddings * state[:, None, :]).sum(-1)
        fields.append(((score - score[:, :1]) / 4).clamp(-5, 5))
    return logits, tokens, values, torch.stack(fields, -1)


class CandidateHead(nn.Module):
    def __init__(self, source):
        super().__init__()
        if source not in SOURCES:
            raise ValueError("Unknown candidate source")
        self.source = source
        mask = [1] * 5 + [int(source in ("near", "split", "combined"))] * 4
        mask += [int(source in ("far", "split", "combined"))] * 4 + [int(source in ("layers", "combined"))] * 3
        self.register_buffer("mask", torch.tensor(mask), persistent=False)
        self.edit = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 1))
        self.error = nn.Sequential(nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.edit[-1].weight)
        nn.init.zeros_(self.edit[-1].bias)

    def forward(self, fields):
        features = fields * self.mask
        # Error prediction has separate parameters. The true answer is never an input.
        summary = torch.cat((features[:, 0], features.mean(1)), 1)
        risk = self.error(summary).squeeze(-1)
        delta = 2 * self.edit(features).squeeze(-1).tanh()
        return delta, risk


def correction(values, delta):
    """Redistribute only the existing probability mass of the top candidates."""
    return F.log_softmax(values + delta, -1) - F.log_softmax(values, -1)


def grouped_correction(values, delta, fields):
    """Keep separate probability budgets for previously seen and unseen tokens."""
    # The first field of each distance range is log(1 + occurrence count).
    seen = (fields[..., 5] > 0) | (fields[..., 9] > 0)
    result = torch.zeros_like(values)
    for group in (seen, ~seen):
        # Empty groups have no output positions. Use a finite normalizer for those rows.
        active = group | ~group.any(-1, keepdim=True)
        before = values.masked_fill(~active, -torch.inf).logsumexp(-1, keepdim=True)
        after = (values + delta).masked_fill(~active, -torch.inf).logsumexp(-1, keepdim=True)
        result = torch.where(group, delta + (before - after), result)
    return result


class CandidateDecoder(nn.Module):
    def __init__(self, base, head, *, count=COUNT, parameter_limit=20_000_000):
        super().__init__()
        self.base, self.head, self.cfg = base, head, base.cfg
        self.count = count
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError("Candidate review exceeds the parameter budget")

    def forward(self, ids, *, positions=None, guard=True, grouped=False):
        logits, tokens, values, fields = extract(self.base, ids, positions, count=self.count)
        delta, risk = self.head(fields)
        change = grouped_correction(values, delta, fields) if grouped else correction(values, delta)
        if guard:
            change = change.masked_fill(risk[:, None] <= 0, 0)
        return logits.reshape(-1, self.cfg.vocab).scatter_add(1, tokens, change).view_as(logits)
