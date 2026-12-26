import unittest
from unittest.mock import Mock

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.stopping import JointPeerDecoder, StopRule, decide
from tests.test_reasoning import small_config


class StoppingTests(unittest.TestCase):
    def test_ties_and_ceiling(self):
        gains = torch.tensor([[0.0, 0.0], [-1.0, -2.0], [0.5, 0.6], [0.5, 0.5], [-1.0, 0.4]])
        take, more = decide(gains, 1, 2)
        self.assertEqual(take.tolist(), [False, False, True, True, False])
        self.assertEqual(more.tolist(), [False, False, True, False, True])
        self.assertFalse(decide(gains, 2, 2)[1].any())

    def test_regression_handles_constant_features(self):
        rule = StopRule()
        x = torch.ones(64, 12)
        x[:, 0] = torch.linspace(-1, 1, 64)
        rule.fit(x, torch.stack((x[:, 0], -x[:, 0]), 1))
        self.assertGreater(rule(x)[-1, 0], 0.95)
        self.assertLess(rule(x)[-1, 1], -0.95)
        with self.assertRaises(ValueError):
            rule.fit(x, torch.ones(63, 2))

    @torch.inference_mode()
    def test_actual_early_exit_and_causality(self):
        torch.manual_seed(594)
        base = Decoder(small_config()).eval()
        model = JointPeerDecoder(base, Peer(base, channels=16)).eval()
        ids = torch.randint(0, 32, (2, 7))
        counter = Mock(return_value=None)
        model.peer.block.register_forward_hook(counter)
        self.assertTrue(torch.equal(model(ids), base(ids)))
        self.assertEqual(counter.call_count, 0)
        scores, used = model(ids, effort="xhigh", adaptive=True, inspect=True)
        torch.testing.assert_close(scores, base(ids))
        self.assertTrue((used == 1).all())
        self.assertEqual(counter.call_count, 1)
        model.rules["1"].weights.bias[1] = 1
        model.rules["2"].weights.bias[0] = 1
        scores, used = model(ids, effort="xhigh", adaptive=True, inspect=True)
        self.assertEqual(counter.call_count, 3)
        self.assertTrue((used == 2).all())
        torch.testing.assert_close(scores, model(ids, effort="medium"))
        torch.testing.assert_close(scores[:, :4], model(ids[:, :4], effort="high", adaptive=True))
        torch.testing.assert_close(
            scores[:, -1], model(ids, positions=(slice(None), -1), effort="xhigh", adaptive=True)
        )
