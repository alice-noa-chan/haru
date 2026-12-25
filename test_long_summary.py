import unittest

import numpy as np

from haru.long_summary import paired_interval


class IntervalTests(unittest.TestCase):
    def test_opposite_seed_changes_cancel_at_every_resample(self):
        group = [[1, 3, -2], [-1, -3, 2]]
        self.assertEqual(paired_interval([group]), dict(mean=0, low=0, high=0))

    def test_source_weights_are_equal_even_with_different_sizes(self):
        groups = [np.ones((2, 2)), np.zeros((2, 6))]
        self.assertEqual(paired_interval(groups), dict(mean=0.5, low=0.5, high=0.5))
        for bad in ([], [np.ones((1, 6))], [np.full((2, 4), np.inf)]):
            with self.assertRaises(ValueError):
                paired_interval(bad)
