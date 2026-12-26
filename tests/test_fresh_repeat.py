import unittest

import numpy as np

from haru.fresh_repeat import repeat_plan, verify_rows
from haru.fresh_trial import plan


class RepeatTests(unittest.TestCase):
    def test_distinct_draw_with_matched_half_and_dense(self):
        original = np.arange(96).reshape(48, 2)
        a = plan(7, original, 200, 32)
        b = repeat_plan(7, original + 96, [200, 32], a)
        arrays = [np.arange(i + 1, i + 201).reshape(-1, 1) for i in (0, 200, 400)]
        verify_rows(arrays, a, b)
        np.testing.assert_array_equal(b["half"][:, 0], b["dense"][:, 0])
        np.testing.assert_array_equal(b["half"][:, 1], b["fresh"][:, 1])
        np.testing.assert_array_equal(np.bincount(b["half"][:, :, 0].flatten()), [48, 43, 5])
        with self.assertRaises(ValueError):
            repeat_plan(7, original, [200, 32], a)
        with self.assertRaises(ValueError):
            verify_rows(arrays, a, a)
