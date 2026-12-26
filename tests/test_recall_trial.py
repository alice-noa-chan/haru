import unittest

import torch

from haru.architecture import Decoder
from haru.recall_trial import ARMS, cache, fit, measure, natural, retrieval
from tests.test_reasoning import small_config


class TrialTests(unittest.TestCase):
    def test_complete_groups_and_preserved_dense_model(self):
        base = Decoder(small_config()).requires_grad_(False)
        rows = [([1, 2, 3, 1], [i, 5 - i]) for i in [2, 3, 3, 2]] * 8
        batch = cache(base, rows)
        self.assertEqual(retrieval(batch.draft, batch)["complete"], 0)
        scores = torch.zeros_like(batch.draft).scatter_(1, batch.targets[:, :1], 1.0)
        self.assertEqual(retrieval(scores, batch)["complete"], 8)
        self.assertEqual(retrieval(scores, batch)["top1"], 32)
        valid = natural(base, torch.randint(0, 32, (8, 49)))
        self.assertEqual(valid.ids.size(1), 48)
        for arm, (linked, _, _) in ARMS.items():
            head = fit(batch, valid, arm, cycles=1)
            report = measure(head, linked, "medium", {"practice": batch}, valid)
            self.assertTrue(0 < report["english"]["nll"] < 100)
            self.assertTrue(all(p.grad is None for p in base.parameters()))
        torch.testing.assert_close(cache(base, rows).draft, batch.draft)
