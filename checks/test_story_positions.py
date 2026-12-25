import unittest

import numpy as np

from checks.story_positions import count
from haru.story_batches import chunks, trim_right


class PositionTests(unittest.TestCase):
    def test_validation_can_be_shorter_than_a_single_update(self):
        lengths = np.array([3, 4])
        self.assertEqual(count(lengths, 16, 8, 4, training=False)["trimmed"], 16)
        with self.assertRaises(ValueError):
            count(lengths, 16, 8, 4, training=True)

    def test_counts_match_live_chunks_with_partial_microbatches(self):
        lengths = np.array([3, 17, 6, 2, 11, 8, 14, 1, 7, 9, 12])
        rows = np.asarray([[2] * n + [1] + [0] * (18 - n) for n in lengths])
        for micro in (1, 2, 3, 5):
            train = count(lengths, 18, 5, micro, training=True)
            actual = [x for i in (0, 5) for x in chunks(rows[i : i + 5], micro, "sorted")]
            self.assertEqual(train["trimmed"], sum(len(x) * (x.shape[1] - 1) for x in actual))
            self.assertEqual(train["unused_targets"], 12)
            valid = count(lengths, 18, 5, micro, training=False)
            groups = [trim_right(rows[i : i + micro], lengths[i : i + micro]) for i in range(0, len(rows), micro)]
            self.assertEqual(valid["trimmed"], sum(len(x) * (x.shape[1] - 1) for x in groups))
            self.assertEqual(valid["unused_rows"], 0)
