import unittest

import torch

from haru.architecture.peer_blend import PeerBlend
from haru.blend_eval import evaluate, metrics


class BlendEvalTests(unittest.TestCase):
    def test_wrong_to_wrong_is_neither_a_fix_nor_a_loss(self):
        draft = torch.tensor([[1, 2], [3, 4]])
        next_top = torch.tensor([[1, 4], [1, 2]])
        loss = torch.ones(2, 2, 6)
        loss[..., 2] = torch.tensor([[0.5, 0.5], [1.5, 1.5]])
        data = dict(
            gold=torch.tensor([[1, 4], [3, 1]]),
            loss=loss,
            gate=torch.zeros_like(draft),
            top=torch.stack([draft, draft] + [next_top] * 4, -1),
        )
        report = metrics(data, torch.full_like(draft, 2))
        self.assertEqual([report[k] for k in ("changed", "fixes", "lost", "net")], [3, 1, 1, 0])
        self.assertEqual(report["mean_weight"], 0.25)
        self.assertAlmostEqual(report["paired_se"], 0.5)

    def test_no_changes_do_not_qualify(self):
        data = dict(
            stats=torch.zeros(3, 4, 12),
            edits=torch.zeros(3, 4, 6, 4),
            top=torch.zeros(3, 4, 6, dtype=torch.long),
            curvature=torch.zeros(3, 4, 6),
            loss=torch.ones(3, 4, 6),
            gold=torch.ones(3, 4, dtype=torch.long),
            gate=torch.zeros(3, 4, dtype=torch.long),
        )
        report = evaluate(PeerBlend(), data)
        self.assertFalse(report["passes"])
        self.assertEqual(report["methods"]["protected"]["counts"], [12, 0, 0, 0, 0, 0])
