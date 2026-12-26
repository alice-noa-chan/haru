import unittest

import numpy as np
import torch

from haru.architecture import Decoder
from haru.fresh_variants import measure, verify_prefix
from haru.generalization import score
from tests.test_reasoning import small_config


class MetricTests(unittest.TestCase):
    def test_correct_baseline_for_each_comparison(self):
        torch.manual_seed(7)
        dense = Decoder(small_config()).eval()
        half = Decoder(small_config()).eval()
        rows = np.random.default_rng(7).integers(32, size=(7, 9), dtype=np.uint16)
        m = measure({"dense": dense, "half": half, "dropout": half}, rows)
        self.assertEqual(m["dropout"]["changed"], 0)
        self.assertEqual(m["dropout"]["reference"], "half")
        self.assertAlmostEqual(m["half"]["delta"], float((score(half, rows) - score(dense, rows)).mean()))
        self.assertEqual(m["half"]["correct"] - m["dense"]["correct"], m["half"]["fixes"] - m["half"]["regressions"])

    def test_unchanged_prefix_through_first_different_update(self):
        before = list(range(48))
        for name, steps in (("early_ramp", 8), ("late_ramp", 24), ("stronger_decay", 1)):
            altered = before.copy()
            altered[steps] = -1
            verify_prefix(name, altered, before)
            altered[steps - 1] = -1
            with self.assertRaises(ValueError):
                verify_prefix(name, altered, before)
