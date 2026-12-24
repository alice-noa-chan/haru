import unittest

import torch

from haru.architecture.association import AssociationHead, evidence
from haru.association_data import assignments
from haru.binding_data import TRAIN_PLACES


class AssociationTests(unittest.TestCase):
    def test_no_future_tokens_in_counts_or_context(self):
        table = torch.rand(10, 5)
        ids = torch.tensor([[1, 2, 3, 1, 4, 5, 3, 2, 2]])
        last = torch.tensor([4])
        head = AssociationHead()
        draft = torch.randn(1, 10)

        def read(tokens):
            return head(*evidence(table, tokens, last), tokens, draft)

        torch.testing.assert_close(read(ids), read(ids[:, :5]))
        self.assertEqual(read(ids)[0, 5], draft[0, 5])
        self.assertLessEqual((read(ids) - draft).sum(), 10)
        features, visible = evidence(table, ids, last)
        out = head(features, visible, ids, draft, repeats=False)
        features[:, :, 5:] = 1
        torch.testing.assert_close(out, head(features, visible, ids, draft, repeats=False))

    def test_unique_transfer_groups(self):
        for split in ("varied", "objects", "reversed", "interruption"):
            rows = list(assignments(split, 96))
            self.assertEqual(len({r.prompt for r in rows}), 384)
            if split != "varied":
                self.assertTrue(set(TRAIN_PLACES).isdisjoint(r.answer for r in rows))
            for i in range(0, len(rows), 4):
                a, b, c, d = rows[i : i + 4]
                self.assertEqual((a.answer, b.answer), (d.answer, c.answer))
                self.assertEqual(a.answer, b.alternative)
