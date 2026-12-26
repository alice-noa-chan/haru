import unittest

import torch

from haru.link_audit import screen


class Fixture:
    vocab = 12

    def __call__(self, ids):
        link = torch.full((*ids.shape, 3), -50.0)
        link[:, :, 0] = 50.0
        query = link.clone()
        link[ids == 2] = torch.tensor([-50.0, 50.0, -50.0])
        query[ids == 7] = torch.tensor([-50.0, 50.0, -50.0])
        return link, query


class AuditTests(unittest.TestCase):
    def test_only_answer_positions_can_trigger(self):
        pairs = [([1, 2, 1, 7], [4]), ([1, 2, 1, 7, 3], [9]), ([1, 2, 1], [7, 4]), ([3, 7], [2])]
        affected = set()
        result = screen(Fixture(), pairs, 8, affected=affected)
        self.assertEqual(affected, {0, 2})
        self.assertEqual(result, dict(answer_tokens=5, requests=3, possible=2))
        self.assertEqual(screen(Fixture(), [pairs[0]], 2)["possible"], 0)
        with self.assertRaises(ValueError):
            screen(Fixture(), [([1], [])], 8)
