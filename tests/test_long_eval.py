import unittest

import numpy as np
import torch

from haru.architecture import Decoder
from haru.joint_eval import token_scores
from haru.long_eval import assess, training_probes
from tests.test_reasoning import small_config


class LongEvalTests(unittest.TestCase):
    def test_same_targets_and_paired_loss(self):
        torch.manual_seed(4)
        rows = np.random.default_rng(4).integers(32, size=(9, 10), dtype=np.uint16)
        base = Decoder(small_config()).eval()
        models = dict(dense=base, half=Decoder(small_config()).eval())
        initial = token_scores({"base": base}, rows, batch_size=4)
        result = assess(models, rows, initial)
        self.assertEqual(result["targets"], 81)
        self.assertEqual(result["metrics"]["dense"]["from_start"], 0)
        half = result["metrics"]["half"]
        self.assertAlmostEqual(np.mean(result["paired_changes"]), half["delta"])
        self.assertEqual(half["correct"] - result["metrics"]["dense"]["correct"], half["fixes"] - half["regressions"])
        with self.assertRaises(ValueError):
            assess(models, rows[::-1].copy(), initial)

    def test_probe_rows_have_identical_exposure(self):
        rows = np.arange(1, 101).reshape(-1, 1)
        ids = np.arange(100).reshape(-1, 2)
        pairs = np.stack((np.zeros_like(ids), ids), axis=-1)
        a = dict(dense=pairs, half=pairs.copy())
        probes = training_probes([rows], a)
        self.assertFalse(set(probes["first"].ravel()) & set(probes["last"].ravel()))
        a["half"][0, 0, 1] = 1
        with self.assertRaises(ValueError):
            training_probes([rows], a)
