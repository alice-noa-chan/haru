import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.reasoning import EFFORTS, ReasoningDecoder
from haru.depth_trial import choose_price, fit, losses, routed, trace
from tests.test_reasoning import small_config


class DepthTrialTests(unittest.TestCase):
    def test_trace_and_live_routes(self):
        model = ReasoningDecoder(Decoder(small_config())).eval()
        rows = torch.randint(0, 32, (5, 9))
        x, y, pred = trace(model, rows)
        for i, key in enumerate(EFFORTS):
            nll, ids = losses(model(rows[:, :-1], effort=key), rows[:, 1:])
            torch.testing.assert_close(nll, y[:, :, i])
            torch.testing.assert_close(ids, pred[:, :, i])
        for key in ("best", "gain"):
            policy = fit(x, y, key)
            rule, _ = choose_price(policy, x, y)
            self.assertLessEqual(rule["mean_depth"], 2)
            result = routed(model, rows, policy, 1000, (y[:, :, 0], pred[:, :, 0]))
            self.assertEqual(result["delta_nll"], 0)
            self.assertEqual(result["depths"], [40, 0, 0, 0, 0])
