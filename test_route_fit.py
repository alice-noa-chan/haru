import unittest

import torch

from haru.architecture.peer_route import FEATURES
from haru.route_fit import fit


class FitTests(unittest.TestCase):
    def test_known_best_depth_is_limited_by_effort(self):
        x = torch.ones(3, 4, FEATURES)
        y = torch.tensor([3.0, 3.4, 2.8, 3.1, 2.6]).expand(3, 4, 5)
        router = fit(x, y)
        for name, expected in (("low", 0), ("medium", 2), ("high", 2), ("xhigh", 4)):
            self.assertTrue((router(x, name) == expected).all())

    def test_gain_changes_with_input(self):
        x = torch.zeros(128, FEATURES)
        x[64:, 0] = 1
        losses = torch.ones(128, 5)
        losses[:64, 1] = 2
        losses[64:, 1] = 0.5
        model = fit(x, losses)
        self.assertEqual(model(x, "xhigh").tolist(), [0] * 64 + [1] * 64)
        losses[2, 1] = float("nan")
        with self.assertRaises(ValueError):
            fit(x, losses)
