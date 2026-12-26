import unittest

import torch

from haru.architecture import Decoder
from haru.joint_pairs import score_pairs, summarize
from haru.joint_trial import make_arm
from haru.v4_relations import score
from tests.test_reasoning import small_config


class JointPairTests(unittest.TestCase):
    def test_same_normalization_as_pilot(self):
        dense = Decoder(small_config())
        model = make_arm(dense, "last", 6)
        with torch.no_grad():
            model.reader.edit[-1].weight.normal_()
        rows = [([1, 3, 4, 5], 2), ([1, 3, 7], 2), ([3, 2, 4, 5], 2), ([3, 2, 7], 2)] * 9
        results = score_pairs({"dense": dense, "last": model}, rows)
        torch.testing.assert_close(results["last"], score(model, rows))
        torch.testing.assert_close(results["last_off"], score(dense, rows))
        with self.assertRaises(ValueError):
            score_pairs({"dense": dense}, rows[:-1])

    def test_small_shift_can_leave_both_predictions_the_same(self):
        values = torch.tensor([[[2.0, 0.0], [1.0, 0.0]], [[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [2.0, 0.0]]])
        report = summarize(values, values)
        self.assertEqual(report["strict"], 1)
        self.assertEqual(report["right_direction"], 2)
        self.assertAlmostEqual(report["mean_shift"], 0)
