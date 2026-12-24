import unittest

import numpy as np

from haru.frequency_probe import holdout
from haru.rate_holdout import additional_rows


class HoldoutTests(unittest.TestCase):
    def test_exclusions(self):
        order = np.random.default_rng(671).permutation(8332)
        plan = {"validation": {"science": order[2800:3000].tolist(), "other": order[3300:3400].tolist()}}
        ids = additional_rows(len(order), plan)
        excluded = set(range(1024)) | set(order[:2688]) | set(holdout(len(order), plan))
        for group in plan["validation"].values():
            excluded.update(group)
        self.assertEqual(len(set(ids)), 512)
        self.assertTrue(set(ids).isdisjoint(excluded))
        self.assertEqual(ids, additional_rows(len(order), plan))
        with self.assertRaises(ValueError):
            additional_rows(len(order), plan, 9000)
