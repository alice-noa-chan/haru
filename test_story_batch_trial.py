import unittest

import numpy as np
import torch

from haru.architecture import Decoder
from haru.story_batch_trial import METHODS, backward, chunks, count_positions
from test_reasoning import small_config


class StoryBatchTests(unittest.TestCase):
    def test_equal_tokens_and_gradients_with_partial_batch(self):
        model = Decoder(small_config())
        rows = np.array([[2] * n + [1] + [0] * (16 - n) for n in (16, 5, 2, 8, 9)])
        for method in METHODS:
            value = backward(model, rows, 2, method)
            grad = torch.cat([p.grad.flatten() for p in model.parameters()])
            if method == "fixed":
                reference = grad
                loss = value
            self.assertAlmostEqual(value, loss, places=5)
            torch.testing.assert_close(grad, reference, atol=1e-6, rtol=1e-5)
        self.assertLess(count_positions(rows, "sorted", 2), count_positions(rows, "fixed", 2))
        rows[0, 2] = 0
        with self.assertRaises(ValueError):
            list(chunks(rows, 2, "sorted"))
