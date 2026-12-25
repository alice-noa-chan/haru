import unittest

import torch

from haru.route_eval import metrics


class RouteMetricTests(unittest.TestCase):
    def test_shuffling_keeps_the_cost_but_breaks_the_assignment(self):
        losses = torch.full((2, 2, 5), 2.0)
        losses[1, :, 2] = 1.0
        top = torch.zeros_like(losses, dtype=torch.long)
        top[1, :, 2] = 1
        data = dict(loss=losses, top=top, gold=torch.ones(2, 2, dtype=torch.long), accepted=top.bool())
        best = metrics(data, torch.tensor([[0, 0], [2, 2]]))
        self.assertEqual(best["counts"], [2, 0, 2, 0, 0])
        self.assertEqual(best["passes"], 1.0)
        self.assertEqual(best["vs_shuffled"], -0.25)
        self.assertEqual(best["fixes"], 2)
        self.assertEqual(best["regressions"], 0)
        self.assertEqual(best["vs_medium"], 0.0)
        reverse = metrics(data, torch.tensor([[2, 2], [0, 0]]))
        self.assertEqual(reverse["passes"], best["passes"])
        self.assertEqual(reverse["vs_shuffled"], 0.25)
