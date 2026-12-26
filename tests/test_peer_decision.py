import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.peer_decision import examples, fit, gains
from tests.test_reasoning import small_config


class GainTests(unittest.TestCase):
    def test_gain_sign(self):
        draft = torch.zeros(1, 2, 4)
        peer = torch.tensor([[[2.0, 0, 0, 0], [0.0, 2, 0, 0]]])
        result = gains(draft, peer, torch.tensor([[0, 0]]))
        self.assertEqual((result > 0).tolist(), [[True, False], [False, True]])
        self.assertTrue(torch.equal(gains(draft, draft, torch.tensor([[0, 0]])), torch.zeros_like(result)))

    def test_all_depths_and_no_target_in_features(self):
        torch.manual_seed(753)
        base = Decoder(small_config()).eval()
        peer = Peer(base, channels=12)
        rows = torch.randint(0, 32, (8, 9))
        inputs, targets = examples(base, peer, rows)
        rows[:, -1] = (rows[:, -1] + 1) % 32
        other, labels = examples(base, peer, rows)
        self.assertTrue(torch.equal(inputs, other))
        self.assertFalse(torch.equal(targets, labels))
        self.assertEqual(set(inputs[:, -1].tolist()), {1, 2, 4, 8})
        gate = fit(inputs, targets)
        self.assertTrue(torch.isfinite(gate(inputs)).all())
