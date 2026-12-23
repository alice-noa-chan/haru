import unittest

from haru.v4_compare import signed_differences


class PairedWindows(unittest.TestCase):
    def test_difference_direction(self):
        result = signed_differences({"a": [2, 4], "b": [3, 2]}, "a")
        self.assertEqual(result["b"], dict(nll=2.5, delta=-0.5, fraction_better=0.5))

    def test_reject_bad_windows(self):
        for rows in ([1], [1, float("nan")], []):
            with self.assertRaises(ValueError):
                signed_differences({"a": [1, 2], "b": rows}, "a")
