"""Optional corrections from a dense block using the shared output embedding."""

from torch import nn
from torch.nn import functional as F


class VocabReview(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.edit = nn.Sequential(nn.Linear(width, 64, bias=False), nn.SiLU(), nn.Linear(64, width, bias=False))
        nn.init.zeros_(self.edit[-1].weight)

    def correction(self, source):
        return 0.35 * self.edit(source).tanh()

    def forward(self, state, source, embedding):
        return F.linear(state + self.correction(source), embedding)


def states(base, ids):
    hidden, rope = base.embed(ids)
    for i, block in enumerate(base.blocks, 1):
        hidden = block(hidden, rope)
        if i == len(base.blocks) // 2:
            middle = F.rms_norm(hidden, (hidden.size(-1),))
    return base.norm(hidden), middle


class JointReview(nn.Module):
    """Train a bounded edit together with all original dense blocks."""

    def __init__(self, base, source, *, parameter_limit=20_000_000):
        super().__init__()
        if source not in ("middle", "last") or base.cfg.mode != "dense" or base.cfg.value_residual:
            raise ValueError("Choose middle or last on a plain dense decoder")
        self.base = base
        self.source = source
        self.reader = VocabReview(base.cfg.width)
        if sum(p.numel() for p in self.parameters()) >= parameter_limit:
            raise ValueError("The reviewer exceeds the parameter budget")

    def forward(self, ids, *, positions=None, compare=False, strength=0.25, detach_source=False):
        if not 0 <= strength <= 1:
            raise ValueError("Review strength must be between zero and one")
        if strength == 0:
            draft = self.base(ids, positions=positions)
            return (draft, draft) if compare else draft
        final, middle = states(self.base, ids)
        if positions is not None:
            final, middle = final[positions], middle[positions]
        source = middle if self.source == "middle" else final
        if detach_source:
            source = source.detach()
        corrected = final + strength * self.reader.correction(source)
        embedding = self.base.embedding.weight
        logits = F.linear(corrected, embedding)
        if compare:
            return F.linear(final, embedding), logits
        return logits
