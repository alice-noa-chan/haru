import unittest

import numpy as np
import torch

from haru.architecture import Decoder
from haru.fresh_long import schedules
from haru.fresh_repeat import repeat_plan
from haru.fresh_trial import plan
from haru.joint_trial import fit, make_arm
from haru.mix_trial import checksum
from tests.test_reasoning import small_config


class LongTests(unittest.TestCase):
    def test_matched_blocks_never_reuse_the_earlier_draws(self):
        order = np.random.default_rng(7).permutation(9000)
        ident = dict(seed=7, batch=2, updates=100, order=checksum(order[:200]))
        first = plan(7, order[5824:5920].reshape(48, 2), 600, 100)
        second = repeat_plan(7, order[7880:7976].reshape(48, 2), [600, 100], first)
        plans = schedules(ident, [9000, 600, 100], first)
        np.testing.assert_array_equal(plans["dense"][:, :, 1].ravel(), order[7976:8360])
        np.testing.assert_array_equal(plans["dense"][:, 0], plans["half"][:, 0])
        for block in np.split(plans["half"], 4):
            np.testing.assert_array_equal(np.bincount(block[:, :, 0].ravel()), [48, 43, 5])
        new = set(map(tuple, plans["half"][:, 1]))
        self.assertEqual(len(new), 192)
        for prior in (first, second):
            self.assertFalse(new & set(map(tuple, prior["fresh"].reshape(-1, 2))))

    def test_checks_do_not_restart_the_optimizer(self):
        base = Decoder(small_config())
        a, b = [make_arm(base, "dense", 7) for _ in range(2)]
        rows = np.random.default_rng(4).integers(32, size=(24, 9), dtype=np.uint16)
        order = np.arange(24).reshape(-1, 2)
        seen = []
        trace = fit(a, rows, order, 0.001, after_update=lambda step, model: seen.append(step))
        self.assertEqual(seen, list(range(1, 13)))
        self.assertEqual(trace, fit(b, rows, order, 0.001))
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
