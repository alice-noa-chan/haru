"""A small prefix reader with position-independent features and an abstention option."""

import torch
from torch import nn
from torch.nn import functional as F


def token_features(tok, rows):
    counts = torch.bincount(torch.as_tensor(rows.astype("int64")).flatten(), minlength=tok.get_vocab_size())
    rarity = 1 - counts.float().log1p() / counts.max().float().log1p()
    features = []
    for token in range(tok.get_vocab_size()):
        piece = tok.decode([token])
        word = piece.strip()
        features.append([piece.startswith(" "), word.isalpha(), word[:1].isupper(), bool(word) and not word.isalnum()])
    return torch.cat((torch.tensor(features, dtype=torch.float32), rarity[:, None]), 1)


def evidence(table, ids, last, *, right=3):
    """Every observation, including repetition counts, ends at the query position."""
    visible = torch.arange(ids.size(1), device=ids.device)[None, :] <= last[:, None]
    counts = table.new_zeros(len(ids), len(table)).scatter_add_(1, ids, visible.float()).gather(1, ids)
    features = torch.cat([table[ids], (counts == 2).float().unsqueeze(-1), (counts > 2).float().unsqueeze(-1)], dim=-1)
    features = features * visible[:, :, None]
    return F.pad(features, (0, 0, 6, right)).unfold(1, 7 + right, 1), visible


class AssociationHead(nn.Module):
    def __init__(self, *, right=3):
        super().__init__()
        self.reader = nn.Sequential(nn.Linear(7 * (7 + right), 64), nn.SiLU(), nn.Linear(64, 1))
        self.threshold = 0.0

    def weights(self, windows, visible, *, repeats=True):
        if not repeats:
            windows = windows.clone()
            windows[:, :, 5:] = 0
        scores = self.reader(windows.flatten(2)).squeeze(-1)
        # A fixed zero logit gives the reader a way to decline all source tokens.
        padded = F.pad(scores.masked_fill(~visible, -torch.inf), (0, 1))
        return padded.softmax(1)[:, :-1]

    def forward(self, windows, visible, ids, draft, *, repeats=True):
        weights = self.weights(windows, visible, repeats=repeats)
        if self.threshold:
            weights = weights * (weights.amax(1, keepdim=True) > self.threshold)
        return draft.scatter_add(1, ids, 10 * weights)
