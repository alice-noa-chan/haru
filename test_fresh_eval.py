import unittest

import numpy as np

from haru.aux_transfer import validation_rows
from haru.fresh_eval import panels, summarize
from haru.generalization import host_rows, sample_rows


class FreshEvalTests(unittest.TestCase):
    def test_skip_all_previously_sampled_hosts(self):
        def source(n):
            return dict(first_valid_rows=list(range(0, 2 * n, 2)), valid=dict(hosts=n, windows=2 * n))

        ed, june = source(500), source(300)
        picked = panels(8332, ed, june)
        _, first = validation_rows(8332, june)
        for rows in picked.values():
            self.assertEqual(len(set(rows)), 64)
        self.assertFalse(set(picked["june"]) & (set(first) | set(host_rows(june, first))))
        self.assertFalse(set(picked["education"]) & set(host_rows(ed)))
        self.assertFalse(set(picked["pilot"]) & set(sample_rows(np.arange(1024, 8332))))
        self.assertGreaterEqual(min(picked["pilot"]), 1024)
        self.assertFalse(set(picked["pilot"]) & set(np.random.default_rng(671).permutation(8332)[:8000]))
        with self.assertRaises(ValueError):
            panels(8332, ed, source(255))

    def test_reject_large_source_regression_even_when_average_improves(self):
        def passes(values):
            metrics = {
                k: dict(metrics=dict(half=dict(delta=v)))
                for k, v in zip(("pilot", "education", "june"), values, strict=True)
            }
            return summarize(metrics, "half")["passes"]

        self.assertTrue(passes([-0.002, -0.002, 0.0]))
        self.assertFalse(passes([-0.01, -0.01, 0.003]))
        self.assertFalse(passes([-0.0005] * 3))
