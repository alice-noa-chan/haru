import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.peer_gate import PeerDecoder, PeerGate
from haru.peer_generation import compare
from tests.test_reasoning import small_config


class GenerationTests(unittest.TestCase):
    @torch.inference_mode()
    def test_rejection_reproduces_dense_continuations(self):
        base = Decoder(small_config()).eval()
        gate = PeerGate()
        gate.net[-1].weight.zero_()
        gate.net[-1].bias.fill_(-1)
        model = PeerDecoder(base, Peer(base, channels=12), gate).eval()
        results = compare(model, torch.tensor([[4, 5, 6], [7, 8, 9]]), 0, 1)
        self.assertEqual(results["medium"], results["dense"])
