import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from haru.architecture import Decoder
from haru.profiles import load_profile
from haru.story_batch_trial import count_positions
from haru.story_batches import METHODS, backward, chunks, trim_right
from haru.v4_pilot import parser, run, verify_sample
from tests.test_reasoning import small_config


class StoryBatchTests(unittest.TestCase):
    def test_trimming_keeps_order_and_final_target(self):
        rows = np.asarray([[2] * n + [1] + [0] * (21 - n) for n in (9, 3, 10)])
        result = trim_right(rows, [9, 3, 10])
        self.assertEqual(result.shape, (3, 17))
        np.testing.assert_array_equal(result, rows[:, :17])
        with self.assertRaisesRegex(ValueError, "real prediction"):
            trim_right(rows, [1, 1, 1])

    def test_resume_preserves_the_same_updates(self):
        for chunk in (0, 7):
            with self.subTest(loss_chunk=chunk):
                self.check_resume(chunk)

    def check_resume(self, chunk):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = np.asarray([[2] * n + [1] + [0] * (16 - n) for n in (15, 5, 2, 9, 12, 7)], dtype="<u2")
            for name in ("train", "valid"):
                rows.tofile(root / (name + ".bin"))
            (root / "tokenizer.json").write_bytes(b"test")
            meta = dict(
                profile="haru",
                vocab=32,
                length=16,
                train=dict(windows=6),
                valid=dict(windows=6),
                pad_id=0,
                sha256=verify_sample(root, {}),
            )
            (root / "manifest.json").write_text(json.dumps(meta))
            args = parser().parse_args(
                [
                    "--profile",
                    "haru",
                    "--data",
                    folder,
                    "--output",
                    str(root / "first"),
                    "--batch",
                    "3",
                    "--story-microbatch",
                    "2",
                    "--loss-chunk",
                    str(chunk),
                    "--device",
                    "cpu",
                    "--updates",
                    "2",
                ]
            )
            profile = replace(load_profile("haru"), config=small_config())
            args.checkpoint_blocks = bool(chunk)
            with patch("haru.profiles.load_profile", return_value=profile):
                args.check_only = True
                original = run(args)
                args.trim_validation = True
                trimmed = run(args)
                self.assertAlmostEqual(original["validation_nll"], trimmed["validation_nll"], places=5)
                self.assertEqual(original["train_nll"], trimmed["train_nll"])
                args.check_only = False
                whole = run(args)
                self.assertEqual(whole["tokens"], 50)
                args.output = root / "split"
                args.stop_after = 1
                self.assertEqual(run(args)["status"], "interrupted")
                args.resume = True
                args.stop_after = 0
                args.trim_validation = False
                with self.assertRaisesRegex(ValueError, "changed"):
                    run(args)
                args.trim_validation = True
                args.story_microbatch = 1
                with self.assertRaisesRegex(ValueError, "changed"):
                    run(args)
                args.story_microbatch = 2
                args.loss_chunk = chunk + 1
                with self.assertRaisesRegex(ValueError, "changed"):
                    run(args)
                args.loss_chunk = chunk
                args.checkpoint_blocks = not args.checkpoint_blocks
                with self.assertRaisesRegex(ValueError, "changed"):
                    run(args)
                args.checkpoint_blocks = bool(chunk)
                self.assertEqual(run(args)["final_nll"], whole["final_nll"])
                weights = [
                    torch.load(root / name / "model.pt", weights_only=True)["model"] for name in ("first", "split")
                ]
                torch.testing.assert_close(*weights, rtol=0, atol=0)

    def test_equal_tokens_and_gradients_with_partial_batch(self):
        model = Decoder(small_config())
        rows = np.array([[2] * n + [1] + [0] * (16 - n) for n in (16, 5, 2, 8, 9)])
        for method in METHODS:
            value = float(backward(model, rows, 2, method))
            grad = torch.cat([p.grad.flatten() for p in model.parameters()])
            if method == "fixed":
                reference = grad
                loss = value
            self.assertAlmostEqual(value, loss, places=5)
            torch.testing.assert_close(grad, reference, atol=1e-6, rtol=1e-5)
        self.assertLess(count_positions(rows, "sorted", 2), count_positions(rows, "fixed", 2))
        rows[0, 2] = 0
        with self.assertRaises(ValueError):
            list(chunks(rows, 2, "sorted"))
