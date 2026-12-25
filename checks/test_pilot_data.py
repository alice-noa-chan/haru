import unittest
from collections import Counter

import numpy as np

from checks.pilot_data import scan


class PilotDataTests(unittest.TestCase):
    def test_matches_count_validation_copies_only_once(self):
        index = Counter()
        rows = np.array([[3, 1, 0, 0], [3, 1, 0, 0], [2, 4, 5, 1]], dtype="<u2")
        valid = scan(rows, 6, 0, 1, validation=True, index=index)
        self.assertEqual(valid["targets"], 5)
        self.assertEqual(valid["repeated_rows"], 1)
        train = scan(rows[[0, 1, 1]], 6, 0, 1, validation=False, index=index)
        self.assertEqual(train["matched_validation_rows"], 2)
        self.assertEqual(train["matched_validation_targets"], 2)
        self.assertEqual(train["longest_match"], 1)

    def test_bad_ids_padding_and_endings(self):
        for row in ([3, 6, 1], [0, 1, 0], [2, 0, 1], [3, 4, 0], [2, 0, 0]):
            with self.subTest(row=row), self.assertRaises(ValueError):
                scan(np.array([row]), 6, 0, 1, validation=True, index=Counter())

    def test_check_continuation_across_scan_blocks(self):
        rows = np.array([[3, 1, 0, 0, 0]] * 4095 + [[3, 4, 5, 6, 0], [6, 4, 1, 0, 0]])
        result = scan(rows, 7, 0, 1, validation=True, index=Counter(), balance_tails=True)
        self.assertEqual(result["eos"], 4096)
        with self.assertRaisesRegex(ValueError, "must end with EOS"):
            scan(rows, 7, 0, 1, validation=True, index=Counter())
        rows[-1, 0] = 5
        with self.assertRaisesRegex(ValueError, "continuation"):
            scan(rows, 7, 0, 1, validation=True, index=Counter(), balance_tails=True)

    def test_unpadded_rows_count_zero(self):
        result = scan(np.array([[2, 0, 3, 0]]), 4, -100, 1, validation=True, index=Counter())
        self.assertEqual(result["targets"], 3)
