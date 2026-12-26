import unittest

import torch

from haru.architecture import Decoder
from haru.count_trial import OBJECTIVES, objective, practice, score
from tests.test_reasoning import small_config


class CountTrialTests(unittest.TestCase):
    def test_avoiding_original_cannot_solve_the_pair(self):
        values = torch.zeros(2, 15)
        values[:, 5] = -4
        values[:, 4] = 2
        values[:, 6] = 1
        args = (values, torch.arange(9), torch.tensor([5, 5]), torch.tensor([1, -1]))
        self.assertLess(objective(*args, "old").item(), 0.01)
        self.assertGreater(objective(*args, "opposite").item(), 0.7)

    def test_training_updates_base_without_future_inputs(self):
        data = dict(choices=list(range(9)), records=[([12, 9, 14], 4, 1), ([12, 10], 4, -1)] * 896)
        model = Decoder(small_config())
        low = practice(data, "cpu", "absolute")(model, 0)
        high = practice(data, "cpu", "absolute", 0.1)(model, 0)
        torch.testing.assert_close(high, 4 * low)
        for key in OBJECTIVES:
            model.zero_grad(set_to_none=True)
            loss = practice(data, "cpu", key)(model, 127)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(model.blocks[0].out.weight.grad.abs().sum().item(), 0)
        data["records"] = data["records"][:2]
        result = score(model, data)
        self.assertEqual(result["items"], 2)
        with self.assertRaises(ValueError):
            practice(data, "cpu", "old")
