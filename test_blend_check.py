import itertools
import unittest

import torch

from haru.blend_check import compare, partitions


class BlendCheckTests(unittest.TestCase):
    def test_held_windows_are_never_used_for_fitting(self):
        seen = []
        for rest, held in partitions(256):
            self.assertEqual(len(set(rest.tolist())), 192)
            self.assertTrue(set(rest.tolist()).isdisjoint(held.tolist()))
            seen.extend(held.tolist())
        self.assertEqual(sorted(seen), list(range(256)))
        with self.assertRaises(ValueError):
            list(partitions(255))

    def test_exact_shuffle_matches_enumeration_with_repeats(self):
        index = torch.tensor([[1, 1, 3], [0, 2, 5]])
        loss = torch.arange(36).reshape(2, 3, 6).double().square()
        top = (loss.remainder(5)).long()
        data = dict(loss=loss, gold=torch.ones_like(index), top=top, gate=torch.zeros_like(index))
        report = compare(data, index)
        expected = []
        for row, actions in zip(loss, index):
            for perm in itertools.permutations(actions.tolist()):
                expected.append(sum(float(x[i]) for x, i in zip(row, perm)) / 3)
        self.assertAlmostEqual(report["vs_shuffle"], report["nll"] - sum(expected) / len(expected))
        same = compare(data, torch.ones_like(index))
        self.assertAlmostEqual(same["vs_shuffle"], 0.0)
        self.assertAlmostEqual(same["net_vs_shuffle"], 0.0)
