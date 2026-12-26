import unittest

import torch

from haru.architecture.association import AssociationHead, evidence
from haru.association_data import assignments
from haru.order_trial import calibrate


class OrderTests(unittest.TestCase):
    def test_matched_assignment_order(self):
        original = list(assignments("varied", 96, 379))
        mixed = list(assignments("mixed", 96, 379))
        self.assertEqual([q.answer for q in original], [q.answer for q in mixed])
        self.assertEqual(sum(a == b for a, b in zip(original, mixed, strict=True)), 192)
        crossed = list(assignments("crossed", 48, 3197))
        self.assertEqual(len({q.prompt for q in crossed}), 192)

    def test_cutoff_and_causal_scores(self):
        ids = torch.randint(0, 30, (512, 24))
        table = torch.rand(30, 5)
        head = AssociationHead(right=6)
        head.threshold = calibrate(head, table, ids)
        draft = torch.randn(512, 30)

        def predict(tokens):
            return head(*evidence(table, tokens, torch.full((512,), 23), right=6), tokens, draft)

        scores = predict(ids)
        self.assertLessEqual(int((scores != draft).any(1).sum()), 5)
        torch.testing.assert_close(scores, predict(torch.cat((ids, ids), 1)))
        head.threshold = 1.0
        self.assertTrue(torch.equal(predict(ids), draft))
