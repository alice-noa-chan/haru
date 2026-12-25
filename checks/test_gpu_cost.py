import unittest

from checks.gpu_cost import PROFILES, combine


class CostTests(unittest.TestCase):
    def test_cheapest_total_can_use_a_higher_hourly_rate(self):
        def record(rate, seconds):
            timing = dict(gpu="test", torch="2.12.1+cu130", steps=256, batch=64, warmup_excluded=64)
            for name in PROFILES:
                timing[name] = dict(
                    full_steps=30984,
                    full_targets=42,
                    block_targets=[4096] * 4,
                    block_seconds=[1] * 4,
                    data_hash=name,
                    extra_seconds=[1] * 4,
                    projected_run_seconds=seconds,
                    targets_per_second=4096,
                    sampled_batch_max=1,
                )
            return dict(
                gpu_name="test",
                timing=timing,
                verification="verified",
                dph_total=rate,
                started=0,
                closed=30,
                ready_seconds=12,
                destroyed=True,
            )

        lengths = {name: dict(train=[1] * 16384, full_steps=30984, full_targets=42) for name in PROFILES}
        rows = combine([record(1, 3600), record(2, 900)], lengths)
        self.assertEqual([r["both_usd"] for r in rows], [1, 2])
        changed = record(1, 1200)
        changed["timing"]["haru"]["data_hash"] = "other"
        with self.assertRaises(ValueError):
            combine([record(1, 3600), changed], lengths)
