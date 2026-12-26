import unittest
from dataclasses import replace

import numpy as np
import torch

from haru.architecture import Decoder
from haru.candidate_coverage import compare, measure, sample_rows
from tests.test_reasoning import small_config


class CoverageTests(unittest.TestCase):
    def test_deduplicate_and_match_size_per_position(self):
        dense = torch.tensor([[1, 2, 3, 4, 5]] * 4)
        extra = torch.tensor([[2, 9, 9], [8, 2, 2], [1, 2, 1], [3, 8, 4]])
        gold = torch.tensor([9, 3, 3, 4])
        seen = torch.tensor([False, True, False, True])
        result = compare(dense, extra, gold, seen, count=2)
        self.assertEqual(
            result,
            dict(
                candidates=13, added=2, dense_added=2, union_only=1, dense_only=1, absent_added=1, absent_dense_added=0
            ),
        )
        with self.assertRaises(ValueError):
            compare(dense[:, :2], extra, gold, seen, count=2)

    def test_sample_is_separate(self):
        used = np.random.default_rng(671).permutation(8300)[:7168]
        self.assertEqual(len(set(sample_rows(8300)) - set(used)), 128)
        with self.assertRaises(ValueError):
            sample_rows(7168)

    def test_initial_hits_match_full_decoder(self):
        torch.manual_seed(30)
        base = Decoder(replace(small_config(), layers=11, vocab=80)).eval()
        windows = torch.randint(0, 80, (3, 9))
        report = measure(base, windows)
        expected = base(windows[:, :-1]).topk(16).indices
        self.assertEqual(report["inside"], int((expected == windows[:, 1:, None]).sum()))
        for row in report["results"].values():
            self.assertEqual(row["added"] - row["dense_added"], row["union_only"] - row["dense_only"])
