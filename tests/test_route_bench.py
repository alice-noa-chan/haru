import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.peer_gate import PeerDecoder, PeerGate
from haru.architecture.peer_route import DepthRouter, RoutedPeer
from haru.route_bench import benchmark
from tests.test_reasoning import small_config


class TimingTests(unittest.TestCase):
    def test_timings_use_real_passes_and_remove_the_counting_hook(self):
        base = Decoder(small_config())
        peer = Peer(base, channels=16)
        model = RoutedPeer(PeerDecoder(base, peer, PeerGate()), DepthRouter()).eval()
        with torch.no_grad():
            model.router.gains.weight.zero_()
            model.router.gains.bias.copy_(torch.tensor([-1.0, -1.0, 1.0, -1.0]))
        report = benchmark(model, torch.randint(0, 32, (3, 8)))
        self.assertEqual(report["counts"]["4"], 3)
        self.assertEqual(report["mean_passes"], 4)
        self.assertTrue(all(len(v) == 4 for v in report["mean_ms_by_round"].values()))
        self.assertFalse(peer.block._forward_hooks)
