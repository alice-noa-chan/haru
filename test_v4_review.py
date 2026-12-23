import unittest

import torch

from haru.v4_model import Config, Decoder
from haru.v4_pilot import review_loss


class ReviewTest(unittest.TestCase):
    def test_control_and_comparison(self):
        cfg = dict(width=16, heads=2, kv_heads=1, layers=4, ffn=16, vocab=32)
        control = Decoder(Config(mode="control", **cfg))
        model = Decoder(Config(mode="hunsu", steps=2, **cfg))
        control.load_state_dict(model.state_dict(), strict=False)
        ids = torch.randint(32, (2, 5))
        scores, draft, edit = model(ids, compare=True)
        torch.testing.assert_close(scores, model(ids))
        torch.testing.assert_close(draft, control(ids))
        self.assertFalse(draft.requires_grad)
        self.assertTrue(edit.requires_grad)
        control(ids).sum().backward()
        self.assertTrue(all(p.grad is None for p in control.blocks[-3].parameters()))

    def test_edit_direction(self):
        scores = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
        targets = torch.tensor([[0, 0]])
        edit = torch.zeros((1, 2), requires_grad=True)
        loss = review_loss(scores, scores.detach(), edit, targets)
        loss.backward()
        self.assertGreater(edit.grad[0, 0], 0)
        self.assertLess(edit.grad[0, 1], 0)
        for offset in (0, 1):
            y = (scores.argmax(-1) + offset) % 2
            self.assertTrue(torch.isfinite(review_loss(scores, scores.detach(), edit, y)))
