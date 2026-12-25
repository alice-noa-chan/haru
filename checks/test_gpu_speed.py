import unittest

import numpy as np

from checks.gpu_speed import BATCH, STEPS, summarize, synthetic


class SpeedTests(unittest.TestCase):
    def test_synthetic_rows_preserve_real_targets_and_padding(self):
        rng = np.random.default_rng(2)
        rows = synthetic([1, 42, 256], 8192, rng)
        self.assertEqual(np.count_nonzero(rows[:, 1:], axis=1).tolist(), [1, 42, 256])
        self.assertEqual(rows[[0, 1, 2], [1, 42, 256]].tolist(), [1] * 3)
        self.assertLess(rows.max(), 8192)
        with self.assertRaises(ValueError):
            synthetic([257], 8192, rng)

    def test_projection_excludes_startup_and_does_not_charge_each_probe_twice(self):
        info = dict(
            train=[100] * (BATCH * STEPS),
            full_steps=30985,
            full_targets=100 * BATCH * 30985,
            mean_max=100,
            sample_max=100,
        )
        report = dict(
            history=[dict(seconds=s) for s in [10, 18, 26]],
            seconds=34,
            seed=1337,
            tokens=sum(info["train"]),
            parameters=5,
            peak_allocated_bytes=500,
            sample_sha256={"train.bin": "abc"},
        )
        result = summarize(report, info, [16, 27, 38, 50])
        self.assertEqual(result["seconds_per_step"], 0.125)
        self.assertEqual(result["targets_per_second"], 51200)
        self.assertAlmostEqual(result["projected_run_seconds"], 30985 * 0.125 + 2 + 6 + 29 * 3 + 4)
