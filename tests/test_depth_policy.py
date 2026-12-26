import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.depth import DepthPolicy, routed_logits
from haru.architecture.reasoning import EFFORTS, ReasoningDecoder
from tests.test_reasoning import small_config


class DepthTests(unittest.TestCase):
    @torch.no_grad()
    def test_uniform_routes_match_every_budget(self):
        model = ReasoningDecoder(Decoder(small_config())).eval()
        policy = DepthPolicy(32)
        policy.net[-1].weight.zero_()
        ids = torch.randint(0, 32, (2, 9))
        for i, (name, count) in enumerate(EFFORTS.items()):
            policy.net[-1].bias.fill_(-1.0)
            if i:
                policy.net[-1].bias[i - 1] = 1.0
            output, limits, passes = routed_logits(model, ids, policy)
            torch.testing.assert_close(output, model(ids, effort=name), rtol=0, atol=0)
            self.assertEqual(count, passes)
            self.assertTrue((limits == count).all())

    @torch.no_grad()
    def test_prefix_and_limit(self):
        model = ReasoningDecoder(Decoder(small_config())).eval()
        policy = DepthPolicy(32)
        ids = torch.arange(16).reshape(2, 8)
        full, limits, _ = routed_logits(model, ids, policy, cap="medium")
        self.assertTrue((limits <= 2).all())
        small, partial, _ = routed_logits(model, ids[:, :4], policy, cap="medium")
        torch.testing.assert_close(partial, limits[:, :4])
        torch.testing.assert_close(full[:, :4], small)
        self.assertEqual(routed_logits(model, ids, policy, price=1e6)[2], 0)
