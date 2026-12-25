import math
import unittest

import torch

from checks.haru_family import losses, paired


class FamilyTests(unittest.TestCase):
    def test_only_score_answer_tokens_in_original_order(self):
        def forward(ids):
            return torch.zeros(*ids.shape, 8)

        rows = [([3, 4, 5, 6, 7], 2), ([6, 7], 1), ([2, 3, 4, 5], 3)]
        for batch in (1, 2, 3):
            actual = losses(forward, rows, batch)
            for n, value in zip([3, 1, 1], actual, strict=True):
                self.assertAlmostEqual(value, n * math.log(8), places=5)

    def test_compare_the_same_passages_and_weight_by_characters(self):
        a = dict(digest="fixed", characters=[10, 5], bits=[30, 10])
        b = {**a, "bits": [31, 15]}
        result = paired(a, b)
        self.assertAlmostEqual(result["delta_bpc"], -0.4)
        self.assertEqual(result["lower_loss"], 2)
        self.assertLess(result["interval_95"][1], 0)
        with self.assertRaises(ValueError):
            paired(a, {**b, "digest": "other"})
