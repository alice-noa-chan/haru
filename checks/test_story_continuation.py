import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from checks.release_validation import compare_epochs, score_split
from haru.architecture import Config
from haru.story_continuation import StoryContinuation, continuation_order, restore_gate
from haru.v4_pilot import parser, run


class ContinuationTests(unittest.TestCase):
    def test_two_fresh_orders_drop_the_tail_once_each(self):
        order = continuation_order(25, 4, 193)
        self.assertEqual(len(order), 48)
        self.assertTrue(np.array_equal(order, continuation_order(25, 4, 193)))
        self.assertFalse(np.array_equal(order[:24], order[24:]))
        for part in (order[:24], order[24:]):
            self.assertEqual(len(set(part)), 24)
            self.assertTrue(np.all((part >= 0) & (part < 25)))

    def test_complete_parent_then_resume_across_boundary(self):
        from haru.architecture import Decoder

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = Config(vocab=32, width=16, layers=4, heads=2, kv_heads=1, ffn=32, context=16)
            meta = dict(vocab=32, length=8)
            for split in ("train", "valid"):
                np.random.default_rng(7).integers(2, 32, (13, 9), dtype="<u2").tofile(root / (split + ".bin"))
                meta[split] = dict(windows=13)
            (root / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
            args = parser().parse_args(
                [
                    "--device",
                    "cpu",
                    "--data",
                    folder,
                    "--output",
                    str(root / "first"),
                    "--batch",
                    "4",
                    "--updates",
                    "3",
                    "--eval-rows",
                    "4",
                    "--warmup",
                    "1",
                    "--muon-lr",
                    "0.001",
                    "--monitor-train-rows",
                    "4",
                    "--checkpoint-every",
                    "2",
                ]
            )
            run(args, cfg)
            parent = args.output / "model.pt"
            sha = hashlib.sha256(parent.read_bytes()).hexdigest()
            continuation = StoryContinuation(parent, sha)
            args.updates = 6
            args.output = root / "whole"
            with self.assertRaisesRegex(ValueError, "one shuffled pass"):
                run(args, cfg)
            full = run(args, cfg, continuation=continuation)
            self.assertEqual(full["tokens"], 192)
            self.assertEqual(full["continuation"]["previous_updates"], 3)
            self.assertIn(3, [r["updates"] for r in full["history"]])
            self.assertLessEqual(full["monitor"]["best_nll"], full["initial_nll"])
            expected = torch.load(args.output / "model.pt", weights_only=True)
            args.output = root / "other"
            args.stop_after = 3
            run(args, cfg, continuation=continuation)
            args.resume, args.stop_after = True, 0
            run(args, cfg, continuation=continuation)
            actual = torch.load(args.output / "model.pt", weights_only=True)
            restored = restore_gate(Decoder(cfg), actual["identity"])
            restored.load_state_dict(actual["model"])
            boundary = torch.load(args.output / "epoch2.pt", weights_only=True)
            self.assertEqual(boundary["completed"], 3)
            self.assertNotIn("optimizers", boundary)
            best = torch.load(args.output / "best.pt", weights_only=True)
            restored.load_state_dict(best["model"])
            rows = np.fromfile(root / "valid.bin", dtype="<u2").reshape(13, 9)
            selection = score_split(restored.eval(), rows, 4, best["validation_nll"])
            scores = compare_epochs(
                restored, args.output, rows, full, dict(selected_update=best["completed"], **selection)
            )
            self.assertEqual(scores["epoch2"]["update"], 3)
            self.assertEqual(scores["epoch3"]["update"], 6)
            self.assertEqual(scores["epoch3_without_gate"]["reserved"]["rows"], 9)
            torch.save(actual, args.output / "epoch2.pt")
            with self.assertRaisesRegex(ValueError, "Mismatched epoch"):
                compare_epochs(restored, args.output, rows, full, dict(selected_update=best["completed"], **selection))
            for k, v in expected["model"].items():
                torch.testing.assert_close(actual["model"][k], v, rtol=0, atol=0)
            self.assertGreater(restored.blocks[-1].gate_update.project[1].weight.abs().sum(), 0)
            self.assertEqual(hashlib.sha256(parent.read_bytes()).hexdigest(), sha)
            with self.assertRaisesRegex(ValueError, "changed"):
                StoryContinuation(parent, "wrong").prepare(Decoder(cfg), None, {}, 3, 4)
