import unittest

import numpy as np
import torch

from haru.architecture import Decoder
from haru.joint_trial import ARMS, fit, make_arm, training_order
from haru.mix_trial import checksum
from tests.test_reasoning import small_config


class JointTrialTests(unittest.TestCase):
    def test_disjoint_after_pilot(self):
        order = np.random.default_rng(7).permutation(6000)
        identity = dict(seed=7, batch=2, updates=100, order=checksum(order[:200]))
        a = training_order(identity, 6000, "scratch")
        b = training_order(identity, 6000, "continue")
        np.testing.assert_array_equal(np.concatenate([a, b]).ravel(), order[5632:5920])
        with self.assertRaises(ValueError):
            training_order(dict(identity, order="wrong"), 6000, "scratch")

    def test_matched_start_and_live_updates(self):
        rows = np.random.default_rng(3).integers(32, size=(4, 9), dtype=np.uint16)
        initial = Decoder(small_config()).requires_grad_(False)
        first = []
        for arm in ARMS:
            model = make_arm(initial, arm, 7)
            loss = fit(model, rows, np.arange(4).reshape(2, 2), 0.001)
            first.append(loss[0])
            base = model if arm == "dense" else model.base
            self.assertFalse(torch.equal(initial.embedding.weight, base.embedding.weight))
            if arm != "dense":
                self.assertGreater(int(model.reader.edit[-1].weight.count_nonzero()), 0)
        self.assertEqual(len(set(first)), 1)
        self.assertTrue(all(p.grad is None for p in initial.parameters()))
