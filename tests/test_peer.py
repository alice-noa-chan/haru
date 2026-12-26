import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer, project, shared_prefix
from tests.test_reasoning import small_config


class PeerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(789)
        self.base = Decoder(small_config()).eval().requires_grad_(False)
        self.ids = torch.randint(0, 32, (2, 9))
        self.anchor, self.rope = shared_prefix(self.base, self.ids)

    def test_full_width_initialization_and_independent_weights(self):
        peer = Peer(self.base, channels=48)
        draft = self.base(self.ids)
        logits = peer.predict(self.base, self.anchor, self.rope, 1)
        torch.testing.assert_close(logits, draft)
        self.assertNotEqual(peer.block.down.weight.data_ptr(), self.base.blocks[-1].down.weight.data_ptr())
        logits.square().mean().backward()
        self.assertIsNotNone(peer.block.qkv_gate.weight.grad)
        self.assertTrue(all(p.grad is None for p in self.base.parameters()))

    def test_causal_refinement_and_selection(self):
        peer = Peer(self.base, channels=16)
        stages = dict(peer.passes(self.anchor, self.rope, 8))
        self.assertEqual(list(stages), [1, 2, 4, 8])
        for n, state in stages.items():
            short = peer.predict(self.base, *shared_prefix(self.base, self.ids[:, :6]), n)
            torch.testing.assert_close(short, project(self.base, peer.norm, state)[:, :6])
        idx = (torch.tensor([0, 1]), torch.tensor([1, 6]))
        torch.testing.assert_close(
            peer.predict(self.base, self.anchor, self.rope, 4, idx), project(self.base, peer.norm, stages[4])[idx]
        )
        with self.assertRaises(ValueError):
            peer.predict(self.base, self.anchor, self.rope, 3)
        with self.assertRaises(ValueError):
            Peer(self.base, channels=16, parameter_limit=1)

    def test_channel_selection(self):
        peer = Peer(self.base, channels=8)
        source = self.base.blocks[-1]
        keep = source.down.weight.norm(dim=0).topk(8).indices
        torch.testing.assert_close(peer.block.down.weight, source.down.weight[:, keep])
        for new, old in zip(peer.block.gate_up.weight.chunk(2), source.gate_up.weight.chunk(2), strict=True):
            torch.testing.assert_close(new, old[keep])
