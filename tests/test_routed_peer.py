import argparse
import unittest
from unittest.mock import Mock, patch

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.peer_gate import PeerDecoder, PeerGate
from haru.architecture.peer_route import DepthRouter, RoutedPeer
from haru.architecture.reasoning import EFFORTS
from haru.inference import review_options
from tests.test_reasoning import small_config


class RoutedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(81)
        base = Decoder(small_config())
        self.model = RoutedPeer(PeerDecoder(base, Peer(base, channels=16), PeerGate()), DepthRouter()).eval()
        self.ids = torch.randint(0, 32, (5, 12))
        self.last = (slice(None), -1)

    @torch.no_grad()
    def test_mixed_batch_runs_only_requested_depths(self):
        block = self.model.decoder.peer.block
        calls = []

        def count(module, inputs, output):
            calls.append(inputs[0].size(0))

        hook = block.register_forward_hook(count)
        with patch.object(self.model.router, "forward", return_value=torch.arange(5)):
            result = self.model(self.ids, positions=self.last, effort="xhigh")
        hook.remove()
        self.assertEqual(sum(calls), 15)
        for i, name in enumerate(EFFORTS):
            expected = self.model.decoder(self.ids[i : i + 1], positions=self.last, effort=name)
            torch.testing.assert_close(result[i : i + 1], expected)

    @torch.no_grad()
    def test_skip_and_ceiling_at_batch_one(self):
        peer = self.model.decoder.peer
        seen = Mock(return_value=None)
        peer.block.register_forward_hook(seen)
        self.model.router.gains.weight.zero_()
        for benefit, budget, passes in ((-1, "xhigh", 0), (1, "none", 0), (1, "medium", 2)):
            self.model.router.gains.bias.copy_(torch.arange(1, 5) * benefit)
            seen.reset_mock()
            value = self.model(self.ids[:1], positions=self.last, effort=budget)
            self.assertEqual(seen.call_count, passes)
            expected = self.model.decoder(self.ids[:1], positions=self.last, effort=budget if passes else "none")
            torch.testing.assert_close(value, expected)
        with self.assertRaises(ValueError):
            self.model(self.ids, positions=None)

    def test_requires_a_peer(self):
        parser = argparse.ArgumentParser()
        with patch.object(parser, "error", side_effect=ValueError):
            with self.assertRaises(ValueError):
                review_options(parser, argparse.Namespace(peer_router="x", peer=None))
