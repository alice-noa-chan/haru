import unittest

import torch
from torch import nn

from haru.architecture import Config, Decoder
from haru.architecture.gate_update import GateUpdate


class GateScalingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(271)
        self.cfg = Config(vocab=64, width=32, heads=4, kv_heads=2, layers=4, ffn=48, context=32)
        self.model = Decoder(self.cfg).eval().requires_grad_(False)
        self.ids = torch.randint(2, 64, (2, 11))

    def test_attention_uses_the_channel_update_and_preserves_cache_parity(self):
        base = self.model(self.ids)

        class Shift(nn.Module):
            def forward(self, normalized, logits):
                return logits.unsqueeze(-1) + 4.0

        self.model.blocks[-1].gate_update = Shift()
        changed = self.model(self.ids)
        self.assertFalse(torch.equal(base, changed))
        cache = self.model.new_cache()
        cache.step(self.ids[:, :4])
        torch.testing.assert_close(cache.step(self.ids[:, 4:]), changed[:, -1])

    def test_equal_budget_identity_and_trainable_signal(self):
        baseline = self.model(self.ids)
        for kind in ("head", "channel"):
            gate = GateUpdate(self.cfg, kind)
            self.assertEqual(sum(x.numel() for x in gate.parameters()), self.cfg.width * self.cfg.heads)
            self.model.blocks[-1].gate_update = gate
            logits = self.model(self.ids)
            # Vectorized sigmoid can round differently after broadcasting to all channels.
            torch.testing.assert_close(logits, baseline, rtol=0, atol=1e-7)
            self.assertTrue(torch.equal(logits.argmax(-1), baseline.argmax(-1)))
            logits.square().mean().backward()
            self.assertGreater(sum(p.grad.abs().sum() for p in gate.parameters()), 0)
            self.assertTrue(all(p.grad is None for p in self.model.embedding.parameters()))

    def test_channels_can_diverge_inside_one_head(self):
        x = torch.ones(1, 2, self.cfg.width)
        g = torch.randn(1, 2, self.cfg.heads)
        gate = GateUpdate(self.cfg, "channel")
        with torch.no_grad():
            gate.project[0].weight.fill_(1.0)
            gate.project[1].weight[0].fill_(0.01)
        actual = gate(x, g)
        self.assertEqual(actual.shape, (1, 2, 4, 8))
        self.assertTrue((actual[..., 0, 0] > actual[..., 0, 1]).all())
        torch.testing.assert_close(actual[..., 1], g)
