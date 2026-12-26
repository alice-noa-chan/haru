import unittest

import torch

from haru.architecture import Decoder
from haru.peer_fit import train_pair
from tests.test_reasoning import small_config


class FitTests(unittest.TestCase):
    def test_only_peers_change(self):
        torch.manual_seed(64)
        base = Decoder(small_config())
        rows = torch.randint(0, 32, (16, 9))
        original = base(rows).detach()
        peers, history = train_pair(base, rows, channels=16)
        self.assertEqual(history["once"][1], history["repeat"][1])
        self.assertEqual(len(history["repeat"]), 4)
        self.assertFalse(torch.equal(peers["once"].block.down.weight, peers["repeat"].block.down.weight))
        self.assertTrue(torch.equal(original, base(rows)))
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        with self.assertRaises(ValueError):
            train_pair(base, rows[:-1], channels=16)
