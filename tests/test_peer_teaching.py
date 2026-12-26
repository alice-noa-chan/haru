import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.teaching import correction_loss, losses, training_loss
from tests.test_reasoning import small_config


class JointLossTests(unittest.TestCase):
    def test_focus_only_changes_peer_gradient(self):
        draft = torch.tensor([2.0, 2.0, 2.0], requires_grad=True)
        previous = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        current = torch.tensor([3.0, 2.0, 1.0], requires_grad=True)
        loss = correction_loss(draft, previous, current, focus=True)
        loss.backward()
        self.assertIsNone(draft.grad)
        self.assertIsNone(previous.grad)
        self.assertGreater(current.grad[0], current.grad[1])
        self.assertGreater(current.grad[1], current.grad[2])
        self.assertAlmostEqual(float(current.grad.sum()), 1, places=5)
        self.assertEqual(correction_loss(draft, previous, current, focus=False).item(), 2)

    def test_same_draft_and_gradients_through_both_branches(self):
        torch.manual_seed(783)
        base = Decoder(small_config())
        peer = Peer(base, channels=16)
        rows = torch.randint(0, 32, (2, 9))
        reference = losses(base(rows[:, :-1]), rows[:, 1:]).mean()
        for depth in (1, 2, 4, 8):
            base.zero_grad()
            peer.zero_grad()
            value, draft, advice = training_loss(base, peer, rows, depth)
            torch.testing.assert_close(draft, reference)
            self.assertTrue(torch.isfinite(advice))
            value.backward()
            for layer in (base.blocks[0], base.blocks[-1], peer.block):
                self.assertGreater(layer.down.weight.grad.abs().sum().item(), 0)
