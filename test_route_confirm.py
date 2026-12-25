import unittest

import torch

from haru.architecture.peer_route import FEATURES
from haru.route_confirm import alternatives, opportunity


class ConfirmationTests(unittest.TestCase):
    def test_oracle_counts_each_target_once(self):
        top = torch.tensor([[[0, 1, 1, 2, 2], [0, 0, 0, 0, 0], [1, 2, 1, 1, 1], [0, 2, 2, 2, 2]]])
        result = opportunity(dict(top=top, gold=torch.ones(1, 4, dtype=torch.long)))
        self.assertEqual(result, dict(any_change=3, recoverable=1, at_risk=1, depth_disagreement=2))

    def test_correctness_can_favor_a_different_depth_from_nll(self):
        x = torch.zeros(4, FEATURES)
        top = torch.tensor([0, 1, 0, 0, 0]).expand(4, 5)
        loss = torch.tensor([0.8, 0.75, 0.7, 0.8, 0.9]).expand(4, 5)
        trained = alternatives(dict(top=top, loss=loss, x=x, gold=torch.ones(4, dtype=torch.long)))
        for model in trained.values():
            self.assertEqual(model(x, "xhigh").tolist(), [1] * 4)
