import unittest

import numpy as np
import torch

from haru.architecture import Decoder
from haru.fresh_trial import VARIANTS, fit_variant
from haru.joint_trial import fit, make_arm, rate_scale
from tests.test_reasoning import small_config


class VariantTests(unittest.TestCase):
    def test_schedule_leaves_the_requested_prefix_unchanged(self):
        for start in (8, 24):
            scales = [rate_scale(i, 48, start) for i in range(1, 49)]
            self.assertEqual(scales[:start], [min(1, i / 8) for i in range(1, start + 1)])
            self.assertTrue(np.all(np.diff(scales[start - 1 :]) < 0))
            self.assertAlmostEqual(scales[-1], 0.1)
        for bad in (7, 48):
            with self.assertRaises(ValueError):
                rate_scale(1, 48, bad)

    def test_ordinary_weights_and_reproducible_training(self):
        rows = np.random.default_rng(1).integers(32, size=(6, 9), dtype=np.uint16)
        order = np.arange(6).reshape(3, 2)
        base = Decoder(small_config()).eval().requires_grad_(False)

        def trial(options):
            model = make_arm(base, "dense", 8)
            norm = model.norm
            losses = fit_variant(model, rows, order, 0.001, **options)
            self.assertIs(model.norm, norm)
            self.assertEqual(model.state_dict().keys(), base.state_dict().keys())
            return model, losses

        plain, trace = trial({})
        ref = make_arm(base, "dense", 8)
        self.assertEqual(trace, fit(ref, rows, order, 0.001))
        torch.testing.assert_close(plain.state_dict(), ref.state_dict(), rtol=0, atol=0)
        first, losses = trial(VARIANTS["dropout"])
        second, repeat = trial(VARIANTS["dropout"])
        self.assertEqual(losses, repeat)
        self.assertNotEqual(losses, trace)
        torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)
        stronger, wd = trial(VARIANTS["stronger_decay"])
        self.assertEqual(trace[0], wd[0])
        self.assertFalse(torch.equal(stronger.embedding.weight, plain.embedding.weight))
