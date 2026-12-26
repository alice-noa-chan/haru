import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.peer_gate import PeerDecoder, PeerGate, choices, statistics
from tests.test_reasoning import small_config


class GateTests(unittest.TestCase):
    def test_abstain_and_optional_contrast(self):
        gain = torch.tensor([[0.0, 0.0], [-1.0, -2.0], [2.0, 3.0], [2.0, 1.0]])
        self.assertEqual(choices(gain).tolist(), [0, 0, 0.25, 0.25])
        self.assertEqual(choices(gain, signed=True).tolist(), [0, 0, -0.25, 0.25])

    def test_stats_ignore_constant_logit_shifts(self):
        a, b = torch.randn(2, 5, 32), torch.randn(2, 5, 32)
        torch.testing.assert_close(statistics(a, b, 2), statistics(a + 4, b - 3, 2))

    @torch.inference_mode()
    def test_causal_and_exact_bypass(self):
        torch.manual_seed(43)
        base = Decoder(small_config()).eval()
        gate = PeerGate()
        model = PeerDecoder(base, Peer(base, channels=16), gate).eval()
        ids = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.equal(base(ids), model(ids)))
        gate.net[-1].weight.zero_()
        gate.net[-1].bias.fill_(-1)
        self.assertTrue(torch.equal(model(ids, effort="medium"), base(ids)))
        gate.net[-1].bias.fill_(1)
        full = model(ids, effort="high")
        self.assertFalse(torch.equal(full, base(ids)))
        torch.testing.assert_close(full[:, :4], model(ids[:, :4], effort="high"))
        torch.testing.assert_close(full[:, -1], model(ids, effort="high", positions=(slice(None), -1)))
        with self.assertRaises(ValueError):
            PeerDecoder(base, model.peer, gate, parameter_limit=1)
