import unittest
from dataclasses import replace

import torch

from haru.v4_model import Decoder
from haru.v4_screen import CANDIDATES, INITIAL_ARMS


class Options(unittest.TestCase):
    def test_prefix_and_gradients(self):
        for name, c in CANDIDATES.items():
            if name in INITIAL_ARMS:
                continue
            with self.subTest(name=name):
                m = Decoder(
                    replace(c, width=32, heads=4, kv_heads=2, ffn=64, layers=7, vocab=32, taper=2 if c.taper else 0)
                )
                ids = torch.randint(32, (2, 8))
                logits = m(ids)
                torch.testing.assert_close(logits[:, :4], m(ids[:, :4]))
                logits.square().mean().backward()
                if c.depth_mix:
                    self.assertGreater(m.mix_depth.grad.abs().sum().item(), 0)
                if c.smear:
                    self.assertGreater(m.mix_previous.grad.abs().sum().item(), 0)
                if c.shared_review:
                    self.assertIsNone(m.blocks[-3].out.weight.grad)
                else:
                    self.assertGreater(m.blocks[-3].out.weight.grad.abs().sum().item(), 0)
