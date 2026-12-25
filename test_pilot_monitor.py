import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from haru.v4_model import Config
from haru.v4_pilot import parser, run


class MonitorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        meta = dict(length=8, vocab=32)
        for split, token in (("train", 5), ("valid", 9)):
            meta[split] = dict(windows=8)
            np.full((8, 9), token, dtype="<u2").tofile(self.root / (split + ".bin"))
        (self.root / "manifest.json").write_text(json.dumps(meta))
        self.config = Config(width=16, heads=2, kv_heads=1, layers=4, ffn=24, vocab=32)
        self.args = parser().parse_args(
            [
                "--data",
                temp.name,
                "--output",
                str(self.root / "trial"),
                "--device",
                "cpu",
                "--batch",
                "2",
                "--updates",
                "4",
                "--warmup",
                "1",
                "--checkpoint-every",
                "1",
                "--monitor-train-rows",
                "2",
                "--lr",
                "0.02",
            ]
        )

    def test_best_weights_survive_later_steps_and_restart(self):
        args = self.args
        args.stop_after = 2
        run(args, self.config)
        snapshot = torch.load(args.output / "resume.pt", weights_only=True)
        self.assertIsNone(snapshot["peak_allocated_bytes"])
        args.stop_after = 0
        args.resume = True
        report = run(args, self.config)
        self.assertIsNone(report["peak_allocated_bytes"])
        self.assertGreater(report["tokens_per_second"], 0)
        best = torch.load(args.output / "best.pt", weights_only=True)
        final = torch.load(args.output / "model.pt", weights_only=True)
        checks = [*report["history"], report["monitor"]["final"]]
        winner = min(checks, key=lambda row: row["nll"])
        self.assertEqual(best["completed"], winner["updates"])
        self.assertEqual(report["monitor"]["best_nll"], winner["nll"])
        for row in checks:
            self.assertAlmostEqual(row["gap"], row["nll"] - row["train_nll"])
        self.assertLessEqual(best["completed"], 2)
        self.assertEqual(final["completed"], 4)
        torch.testing.assert_close(best["model"], snapshot["best"]["model"], rtol=0, atol=0)
        self.assertLess(checks[-1]["train_nll"], checks[0]["train_nll"])
        self.assertGreater(checks[-1]["nll"], winner["nll"])
        args.output = self.root / "plain"
        args.resume = False
        args.monitor_train_rows = 0
        self.assertNotIn("monitor", run(args, self.config))
        self.assertFalse((args.output / "best.pt").exists())
        plain = torch.load(args.output / "model.pt", weights_only=True)
        torch.testing.assert_close(final["model"], plain["model"], rtol=0, atol=0)

    def test_monitor_cannot_read_future_training_rows(self):
        for size in (-1, 3):
            self.args.monitor_train_rows = size
            with self.assertRaisesRegex(ValueError, "first check"):
                run(self.args, self.config)

    def test_resume_requires_same_monitor(self):
        self.args.stop_after = 2
        run(self.args, self.config)
        self.args.resume = True
        self.args.stop_after = 0
        self.args.monitor_train_rows = 1
        with self.assertRaisesRegex(ValueError, "changed"):
            run(self.args, self.config)

    def test_resume_rejects_a_bad_cursor_or_partial_optimizer_before_writing(self):
        args = self.args
        args.stop_after = 2
        args.muon_lr = 0.01
        run(args, self.config)
        args.resume, args.stop_after = True, 0
        path = args.output / "resume.pt"
        original = path.read_bytes()
        for damage, message in [
            (lambda s: s.update(completed=0), "intermediate"),
            (lambda s: s.update(completed=3), "position"),
            (lambda s: s["history"][0].update(updates=2), "order"),
            (lambda s: s["history"][0].update(nll=float("nan")), "loss"),
            (lambda s: s.update(elapsed=0), "position"),
            (lambda s: s["optimizers"][0]["state"].pop(0), "missing"),
            (lambda s: s["optimizers"][0]["state"][0].pop("momentum_buffer"), "buffer"),
            (lambda s: s["optimizers"][1]["state"][0].update(step=torch.tensor(1)), "step"),
            (lambda s: s["optimizers"][1]["state"][0].update(exp_avg=torch.zeros(1)), "buffer"),
        ]:
            with self.subTest(message=message):
                path.write_bytes(original)
                state = torch.load(path, weights_only=True)
                damage(state)
                torch.save(state, path)
                damaged = path.read_bytes()
                with self.assertRaisesRegex(ValueError, message):
                    run(args, self.config)
                self.assertEqual(path.read_bytes(), damaged)
                self.assertFalse((args.output / "model.pt").exists())
