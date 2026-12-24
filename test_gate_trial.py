import unittest

import torch

from haru.architecture.intervention import STATS
from haru.gate_cache import Examples
from haru.gate_trial import ARMS, acceptable, calibrate, choose, fit, metrics, objective, scores


class GateTrialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        top = torch.tensor([[False, False, True, True], [True, True, False, False]] * 64)
        nll = torch.where(top, 0.5, 2.0)
        self.data = Examples(torch.randn(128, STATS + 8), nll, top, top, top != top[:, :1])

    def test_harm_has_larger_gradient(self):
        logits = torch.zeros((128, 1), requires_grad=True)
        objective(logits, self.data, "risk").backward()
        self.assertLess(logits.grad[0], 0)
        self.assertGreater(logits.grad[1], 0)
        self.assertAlmostEqual(float(-logits.grad[1] / logits.grad[0]), 3.0, places=5)

    def test_deny_all_and_exact_count(self):
        pred = scores(torch.full((128, 1), 120.0))
        self.assertFalse(choose(pred, 1.0).any())
        raw = metrics(self.data, choose(pred, 0.5))
        self.assertEqual((raw["fixes"], raw["regressions"]), (64, 64))
        self.assertFalse(acceptable(raw))
        self.assertTrue(acceptable(metrics(self.data, choose(pred, 1.0))))

    def test_all_fit_paths_and_calibration(self):
        for arm in ARMS:
            gate = fit(self.data, self.data, arm, steps=4)
            rule = calibrate(gate, self.data, self.data)
            self.assertTrue(acceptable(rule["english"]))
            self.assertTrue(0 <= rule["cutoff"] <= 1)
            self.assertTrue(torch.isfinite(gate(self.data.features)).all())
