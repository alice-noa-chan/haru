import unittest
from dataclasses import replace

import numpy as np
import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateDecoder, CandidateHead, extract
from haru.candidate_trial import collect
from haru.mix_trial import checksum
from haru.width_data import indices, narrow
from tests.test_reasoning import small_config


class WidthDataTests(unittest.TestCase):
    def test_disjoint_samples(self):
        order = np.random.default_rng(10).permutation(8200)
        identity = dict(seed=10, updates=4, batch=32, order=checksum(order[:128]))
        splits = indices(identity, 8200, 8200)
        valid = np.random.default_rng(671).permutation(8200)
        self.assertEqual(len(set(splits["fit"]) - set(order[: 128 + 7168])), 512)
        self.assertEqual(len((set(splits["first"]) | set(splits["repeat"])) - set(valid[:7296])), 256)
        with self.assertRaises(ValueError):
            indices(identity, 8200, 7510)

    @torch.no_grad()
    def test_cached_control_matches_original_width(self):
        torch.manual_seed(134)
        base = Decoder(replace(small_config(), vocab=72, layers=11)).eval()
        rows = torch.randint(0, 72, (4, 20))
        data = collect(base, rows, count=32)
        old = collect(base, rows)
        self.assertTrue((data.target >= 16).any())
        for a, b in zip(narrow(data, 16), old, strict=True):
            torch.testing.assert_close(a, b)
        with self.assertRaises(ValueError):
            narrow(old, 32)
        with self.assertRaises(ValueError):
            extract(base, rows, count=8)
        head = CandidateHead("combined")
        head.edit[-1].weight.normal_()
        model = CandidateDecoder(base, head, count=32)
        out = model(rows, guard=False)
        torch.testing.assert_close(out[:, :8], model(rows[:, :8], guard=False))
        torch.testing.assert_close(out.logsumexp(-1), base(rows).logsumexp(-1))
