import unittest

import numpy as np
import torch

from haru.architecture import Decoder
from haru.frequency_probe import buckets, holdout, measure
from tests.test_reasoning import small_config


class FrequencyTests(unittest.TestCase):
    def test_counts_exclude_first_column(self):
        train = np.array([[2999, 2800, 1]] * 8, dtype=np.uint16)
        labels = buckets(train, 3000)
        self.assertEqual(int(labels[2999]), 2)
        self.assertEqual(int(labels[2800]), 0)
        self.assertEqual(int((labels == 0).sum()), 512)
        order = np.random.default_rng(671).permutation(3000)
        ids = holdout(3000, {"validation": {"science": order[2688:2720].tolist()}})
        self.assertEqual(ids, order[2720:2848].tolist())

    def test_disjoint_token_groups(self):
        report = measure(Decoder(small_config()), torch.arange(32).reshape(4, 8), torch.arange(32) % 3)
        for key in ("correct", "count"):
            self.assertEqual(report["all"][key], sum(report[g][key] for g in ("common", "middle", "tail")))
        self.assertEqual(report["all"]["count"], 28)
        total = sum(report[g]["count"] * report[g]["nll"] for g in ("common", "middle", "tail"))
        self.assertAlmostEqual(total / 28, report["all"]["nll"])
