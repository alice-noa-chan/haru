import unittest

import numpy as np
import torch

from checks.joint_trial import draw


class JointTrialTests(unittest.TestCase):
    def test_draw_is_reproducible_and_never_samples_padding(self):
        rows = np.zeros((8, 257), dtype="<u2")
        rows[:6, :65] = np.arange(2, 8)[:, None]
        sample = draw(rows, 6, 72)
        self.assertTrue(torch.equal(sample, draw(rows, 6, 72)))
        self.assertEqual(sorted(sample[:, 0].tolist()), list(range(2, 8)))
        self.assertEqual(tuple(sample.shape), (6, 65))
        with self.assertRaises(ValueError):
            draw(rows, 7, 72)
