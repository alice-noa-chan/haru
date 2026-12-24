import unittest

import numpy as np

from haru.fresh_trial import materialize, plan


class FreshTrialTests(unittest.TestCase):
    def test_nested_replacements_have_matched_sources(self):
        original = np.arange(96).reshape(48, 2)
        a = plan(1337, original, 200, 100)
        b = plan(1337, original, 200, 100)
        for key, counts in (("dense", [96, 0, 0]), ("half", [48, 43, 5]), ("fresh", [0, 86, 10])):
            np.testing.assert_array_equal(a[key], b[key])
            np.testing.assert_array_equal(np.bincount(a[key][:, :, 0].flatten(), minlength=3), counts)
            self.assertEqual(len(np.unique(a[key].reshape(-1, 2), axis=0)), 96)
        np.testing.assert_array_equal(a["dense"][:, :, 1], original)
        np.testing.assert_array_equal(a["half"][:, 0], a["dense"][:, 0])
        np.testing.assert_array_equal(a["half"][:, 1], a["fresh"][:, 1])
        with self.assertRaises(ValueError):
            plan(1337, original, 85, 100)

    def test_materialize_checks_content_across_sources(self):
        x = np.array([[1, 2], [3, 4]])
        y = np.array([[3, 4], [7, 8]])
        z = np.array([[[0, 0], [1, 1]]])
        np.testing.assert_array_equal(materialize([x, y], z), [[1, 2], [7, 8]])
        for bad in ([[0, 1], [1, 0]], [[0, 0], [2, 0]], [[0, -1], [1, 1]]):
            with self.assertRaises(ValueError):
                materialize([x, y], np.array(bad))
