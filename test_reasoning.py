import unittest
from unittest.mock import Mock

import torch

from haru.architecture import Config, Decoder
from haru.architecture.reasoning import EFFORTS, PATHS, ReasoningDecoder
from haru.profiles import load_profile


def small_config():
    return Config(vocab=32, width=32, layers=5, heads=4, kv_heads=2, ffn=48)


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = ReasoningDecoder(Decoder(small_config())).eval()
        self.ids = torch.randint(0, 32, (2, 7))

    @torch.no_grad()
    def test_budget_and_weight_sharing(self):
        model = self.model
        player, peer = Mock(return_value=None), Mock(return_value=None)
        model.base.blocks[-3].register_forward_hook(player)
        model.hunsu.review.register_forward_hook(peer)
        for path in PATHS:
            for effort, steps in EFFORTS.items():
                player.reset_mock()
                peer.reset_mock()
                model(self.ids, effort=effort, path=path)
                self.assertEqual(player.call_count, 1 + steps * (path != "hunsu"))
                self.assertEqual(peer.call_count, steps * (path != "loop"))
        with torch.device("meta"):
            large = ReasoningDecoder(load_profile("sora").build())
            self.assertEqual(sum(p.numel() for p in large.parameters()), 19_600_513)

    @torch.no_grad()
    def test_none_and_rejected_edits_match_dense(self):
        m = self.model
        expected = m.base(self.ids)
        torch.testing.assert_close(m(self.ids), expected, rtol=0, atol=0)
        m.hunsu.gate.weight.zero_()
        m.hunsu.gate.bias.fill_(-4)
        count = Mock(return_value=None)
        m.hunsu.review.register_forward_hook(count)
        actual = m(self.ids, effort="xhigh", adaptive=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(count.call_count, 1)

    @torch.no_grad()
    def test_causal_and_selected_logits(self):
        for path in PATHS:
            for adaptive in (True, False):
                opts = dict(path=path, effort="high", adaptive=adaptive)
                full = self.model(self.ids, **opts)
                prefix = self.model(self.ids[:, :4], positions=(slice(None), -1), **opts)
                torch.testing.assert_close(prefix, full[:, 3], atol=1e-6, rtol=1e-5)

    def test_review_gradients_and_validation(self):
        m = self.model.train()
        m.base.requires_grad_(False)
        result = m(self.ids, effort="xhigh", inspect=True, positions=(slice(None), -1))
        self.assertFalse(result.before.requires_grad)
        self.assertEqual(result.gate_logits.shape, (2,))
        result.logits.square().mean().backward()
        self.assertTrue((m.phase.grad.abs().sum(-1) > 0).all())
        self.assertTrue(all(p.grad is not None for p in m.hunsu.parameters()))
        self.assertTrue(all(p.grad is None for p in m.base.parameters()))
        for opts in (dict(effort="max"), dict(path="bad"), dict(effort="low", adaptive=True), dict(inspect=True)):
            with self.assertRaises(ValueError):
                m(self.ids, **opts)
        with self.assertRaises(ValueError):
            ReasoningDecoder(m.base, parameter_limit=1)
