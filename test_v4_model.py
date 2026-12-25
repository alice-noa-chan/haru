import unittest

import torch

from haru.architecture.attention import aligned_values
from haru.v4_model import Config, Decoder


class ModelTest(unittest.TestCase):
    def test_gated_value_rows_are_aligned_without_changing_gradients(self):
        packed = torch.randn(2, 9, 1292, dtype=torch.bfloat16, requires_grad=True)
        values = packed[:, :, 1024:1280].view(2, 9, 4, 64).transpose(1, 2)
        self.assertEqual(values.stride(2) % 8, 4)
        aligned = aligned_values(values)
        self.assertTrue(all(s % 8 == 0 for s in aligned.stride()[:-1]))
        self.assertIs(aligned_values(aligned), aligned)
        torch.testing.assert_close(aligned, values)
        aligned.sum().backward()
        self.assertTrue((packed.grad[:, :, 1024:1280] == 1).all())
        self.assertFalse(packed.grad[:, :, 1280:].any())

    def test_budget(self):
        for mode in ("dense", "loop", "hunsu"):
            with torch.device("meta"):
                m = Decoder(Config(mode=mode))
            self.assertLess(sum(p.numel() for p in m.parameters()), 20_000_000)

    def test_causal_and_gradients(self):
        torch.manual_seed(13)
        for mode in ("dense", "loop", "hunsu"):
            c = Config(
                mode=mode, steps=1 if mode == "dense" else 2, width=32, heads=4, kv_heads=2, ffn=48, layers=5, vocab=64
            )
            m = Decoder(c)
            ids = torch.randint(64, (2, 8))
            logits = m(ids)
            torch.testing.assert_close(logits[:, :5], m(ids[:, :5]))
            logits.square().mean().backward()
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in m.parameters()))
            if mode == "hunsu":
                self.assertGreater(m.edit.weight.grad.abs().sum().item(), 0.0)
                self.assertFalse(torch.equal(logits, m(ids, bypass=True)))

    def test_loop_once(self):
        c = dict(width=32, heads=4, kv_heads=2, ffn=48, layers=5, vocab=64)
        a, b = Decoder(Config(**c)), Decoder(Config(**c, mode="loop"))
        b.load_state_dict(a.state_dict())
        ids = torch.randint(64, (2, 8))
        torch.testing.assert_close(a(ids), b(ids))
