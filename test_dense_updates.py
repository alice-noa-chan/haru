import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture import Config, Decoder
from haru.v4_pilot import backward_fixed, longest_rows, parser, rate_change, rate_factor, run


class DenseUpdates(unittest.TestCase):
    def test_longest_check_crosses_blocks_and_breaks_ties_by_source_order(self):
        rows = np.zeros((5000, 9), dtype="<u2")
        rows[:, :2] = 1
        rows[[50, 4000, 4097], :7] = 1
        rows[4999] = 1
        self.assertEqual(longest_rows(rows, 3, 0).tolist(), [4999, 50, 4000])
        self.assertEqual(longest_rows(rows, 1, 0).tolist(), [4999])
        with self.assertRaisesRegex(ValueError, "padded"):
            longest_rows(rows, 2, -100)

    def test_longest_check_cannot_change_the_training_schedule(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory))
            args.check_longest = True
            with self.assertRaisesRegex(ValueError, "check-only"):
                run(args, self.cfg)
            self.assertFalse(args.output.exists())

    def setUp(self):
        torch.manual_seed(17)
        self.cfg = Config(vocab=32, width=16, layers=4, heads=2, kv_heads=1, ffn=24)
        self.rows = torch.randint(0, 32, (15, 9))

    def test_short_last_group_preserves_every_gradient(self):
        model = Decoder(self.cfg)
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        def loss(rows):
            return F.cross_entropy(model(rows[:, :-1]).transpose(1, 2), rows[:, 1:])

        batch = self.rows[:5]
        reference = loss(batch)
        reference.backward()
        gradients = [p.grad for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        actual = backward_fixed(batch, 2, loss, scaler)
        torch.testing.assert_close(actual, reference)
        for param, expected in zip(model.parameters(), gradients, strict=True):
            torch.testing.assert_close(param.grad, expected, rtol=1e-5, atol=1e-6)

    def make_args(self, root):
        meta = {"length": 8, "vocab": 32}
        for name in ("train", "valid"):
            meta[name] = {"windows": len(self.rows)}
            self.rows.numpy().astype(np.dtype("<u2")).tofile(root / f"{name}.bin")
        (root / "manifest.json").write_text(json.dumps(meta), encoding="utf-8")
        return parser().parse_args(
            [
                "--data",
                str(root),
                "--output",
                str(root / "whole"),
                "--device",
                "cpu",
                "--updates",
                "3",
                "--batch",
                "5",
                "--microbatch",
                "2",
                "--eval-rows",
                "4",
                "--loss-chunk",
                "7",
                "--checkpoint-blocks",
                "--muon-lr",
                "0.01",
            ]
        )

    def test_resume_preserves_weights_and_data_order(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_args(root)
            args.warmup = 1
            args.cosine_end = 0.1
            whole = run(args, self.cfg)
            self.assertEqual(whole["tokens"], 120)
            self.assertEqual(whole["cosine_end"], 0.1)
            args.output = root / "split"
            args.stop_after = 1
            run(args, self.cfg)
            args.resume = True
            args.stop_after = 0
            args.cosine_end = 0.2
            with self.assertRaisesRegex(ValueError, "changed"):
                run(args, self.cfg)
            args.cosine_end = 0.1
            args.microbatch = 3
            with self.assertRaisesRegex(ValueError, "changed"):
                run(args, self.cfg)
            args.microbatch = 2
            split = run(args, self.cfg)
            self.assertEqual(whole["order_sha256"], split["order_sha256"])
            self.assertEqual(whole["final_nll"], split["final_nll"])
            weights = [torch.load(root / name / "model.pt", weights_only=True)["model"] for name in ("whole", "split")]
            torch.testing.assert_close(*weights, rtol=0, atol=0)

    def test_check_only_stops_before_the_first_optimizer_step(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory))
            args.check_only = True
            with patch.object(torch.optim.Muon, "step") as muon, patch.object(torch.optim.AdamW, "step") as adam:
                result = run(args, self.cfg)
                muon.assert_not_called()
                adam.assert_not_called()
            self.assertEqual(result["status"], "checked")
            self.assertEqual(result["checked_targets"], 40)
            self.assertEqual(result["planned_rows"], 15)
            self.assertGreater(result["gradient_norm"], 0)
            self.assertFalse(args.output.exists())
            args.updates += 1
            with self.assertRaisesRegex(ValueError, "shuffled pass"):
                run(args, self.cfg)
            args.resume = True
            with self.assertRaisesRegex(ValueError, "fresh dense"):
                run(args, self.cfg)

    def test_cosine_schedule_uses_the_full_run_length(self):
        rates = [rate_factor(i, 2, 6, 0.1) for i in range(1, 7)]
        self.assertEqual(rates[:2], [0.5, 1.0])
        self.assertAlmostEqual(rates[3], 0.55)
        self.assertAlmostEqual(rates[-1], 0.1)
        self.assertEqual(rates[1:], sorted(rates[1:], reverse=True))
        self.assertEqual([rate_factor(i, 2, 4) for i in range(1, 5)], [0.5, 1, 1, 1])
        args = parser().parse_args("--data x --output y --updates 4 --warmup 1".split())
        for args.cosine_end in (0, 1, -1, float("nan")):
            with self.assertRaises(ValueError):
                rate_change(args)
        args.cosine_end, args.switch_after, args.later_lr = 0.1, 2, 0.0004
        with self.assertRaisesRegex(ValueError, "single rate switch"):
            rate_change(args)

    def test_invalid_microbatch_cannot_create_a_run(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory))
            for size in (-1, 6):
                args.microbatch = size
                with self.assertRaisesRegex(ValueError, "microbatch"):
                    run(args, self.cfg)
            self.assertFalse(args.output.exists())

    def test_invalid_rates_do_not_create_a_run(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory))
            for args.lr, args.muon_lr in [(float("nan"), 0), (0, 0.01), (0.01, float("inf")), (0.01, -0.01)]:
                with self.assertRaisesRegex(ValueError, "rate"):
                    run(args, self.cfg)
            self.assertFalse(args.output.exists())

    def test_bad_gradient_stops_both_optimizers_before_either_step(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args(Path(directory))
            model = Decoder(self.cfg, checkpoint_blocks=True)
            model.embedding.weight.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
            initial = {name: weight.detach().clone() for name, weight in model.named_parameters()}
            with patch("haru.v4_pilot.Decoder", return_value=model):
                with self.assertRaisesRegex(RuntimeError, "non-finite"):
                    run(args, self.cfg)
            torch.testing.assert_close(model.state_dict(), initial, rtol=0, atol=0)
            self.assertFalse((args.output / "model.pt").exists())
            self.assertFalse((args.output / "report.json").exists())
