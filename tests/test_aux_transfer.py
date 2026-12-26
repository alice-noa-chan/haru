import unittest

import numpy as np

from haru.aux_transfer import validation_rows


class TransferTests(unittest.TestCase):
    def test_distinct_sources_and_rows(self):
        recent = dict(first_valid_rows=list(range(0, 160, 2)), valid=dict(hosts=80, windows=160))
        original, web = validation_rows(8200, recent)
        self.assertFalse(set(original) & set(np.random.default_rng(671).permutation(8200)[:7936]))
        self.assertEqual(len(set(web)), 64)
        self.assertTrue(set(web) <= set(recent["first_valid_rows"]))
        with self.assertRaises(ValueError):
            validation_rows(8200, dict(recent, first_valid_rows=[0] * 80))
        with self.assertRaises(ValueError):
            validation_rows(8200, dict(recent, first_valid_rows=list(range(79)) + [160]))
        with self.assertRaises(ValueError):
            validation_rows(7999, recent)
