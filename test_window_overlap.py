import unittest

import numpy as np

from haru.window_overlap import overlap


class WindowOverlapTests(unittest.TestCase):
    def test_counts_match_exhaustive_search_across_chunks(self):
        rng = np.random.default_rng(405)
        train = rng.integers(0, 8, size=(1030, 14), dtype=np.uint16)
        panels = {"a": train[[1025, 1, 1]], "b": train[[3, 1026]]}
        masks = {"even": np.arange(len(train)) % 2 == 0, "odd": np.arange(len(train)) % 2 == 1}
        for width in (4, 8, 13):
            report = overlap(train, masks, panels, width)
            for key, mask in masks.items():
                spans = {row[j : j + width].tobytes() for row in train[mask] for j in range(15 - width)}
                for name, rows in panels.items():
                    hits = np.array(
                        [[row[j : j + width].tobytes() in spans for j in range(15 - width)] for row in rows]
                    )
                    self.assertEqual(
                        report[key][name], dict(positions=hits.sum(), windows=hits.any(axis=1).sum(), total=hits.size)
                    )

    def test_bucket_collisions_and_cross_row_joins_do_not_count(self):
        train = np.array([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], dtype=np.uint16)
        test = np.array([[1, 99, 3, 4, 5, 6], [4, 5, 6, 7, 8, 9]], dtype=np.uint16)
        hits = overlap(train, {"all": [True, True]}, {"val": test}, 6)
        self.assertEqual(hits["all"]["val"]["positions"], 0)
