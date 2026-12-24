import unittest
from unittest.mock import Mock

import numpy as np

from haru.mix_trial import classify, compare, select, training_orders


class MixTrialTests(unittest.TestCase):
    def test_selection_and_balanced_replacement(self):
        self.assertEqual(classify("water water water"), "other")
        tok = Mock()
        tok.decode_batch.return_value = ["water energy heat", "add mix pour"] * 4
        groups = select(np.zeros((12, 2)), np.arange(12), tok, 4)
        orders = training_orders(groups)
        self.assertEqual(orders, {"uniform": [0, 1, 2, 3], "enriched": [0, 4, 2, 5]})
        with self.assertRaises(ValueError):
            training_orders(dict(groups, science=groups["random"]))
        with self.assertRaises(ValueError):
            select(np.zeros((4, 2)), np.arange(4), tok, 4)

    def test_paired_effect(self):
        result = compare({"a": [1, 3]}, {"a": [2, 1]})["a"]
        self.assertEqual(result["better"], 1)
        self.assertEqual(result["delta"], -0.5)
        self.assertAlmostEqual(result["paired_se"], 1.5)
