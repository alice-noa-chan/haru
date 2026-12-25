"""An independent dense decoder for training with normalization around both branches."""

from torch import nn

from haru.architecture.decoder import Decoder


class PeriDecoder(Decoder):
    """Keep the residual path intact and normalize branch outputs before addition."""

    def __init__(self, c, *, parameter_limit=20_000_000, checkpoint_blocks=False):
        if c.mode != "dense" or c.value_residual or c.smear:
            raise ValueError("Use the standard dense path for the normalization study")
        extra = (2 * c.layers + 1) * c.width
        super().__init__(c, parameter_limit=parameter_limit - extra, checkpoint_blocks=checkpoint_blocks)
        self.embedding_norm = nn.RMSNorm(c.width, eps=1e-6)
        for block in self.blocks:
            block.out = nn.Sequential(block.out, nn.RMSNorm(c.width, eps=1e-6))
            block.down = nn.Sequential(block.down, nn.RMSNorm(c.width, eps=1e-6))

    def embed(self, ids, *, offset=0):
        hidden, rope = super().embed(ids, offset=offset)
        return self.embedding_norm(hidden), rope
