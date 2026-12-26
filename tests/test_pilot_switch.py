import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from haru.v4_model import Config
from haru.v4_pilot import parser, rate_change, run


class SwitchTests(unittest.TestCase):
    def test_boundary(self):
        args = parser().parse_args("--data x --output y --warmup 2 --updates 6".split())
        self.assertEqual(rate_change(args), {})
        for after, lr in [(None, 0.001), (2, None), (1, 0.001), (6, 0.001), (2, float("nan"))]:
            args.switch_after, args.later_lr = after, lr
            with self.assertRaises(ValueError):
                rate_change(args)

    def test_branch_matches_uninterrupted_schedule(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            meta = dict(length=8, vocab=32)
            for split in ("train", "valid"):
                meta[split] = dict(windows=8)
                (np.arange(72, dtype="<u2") % 32).tofile(root / (split + ".bin"))
            (root / "manifest.json").write_text(json.dumps(meta))
            cfg = Config(width=16, heads=2, kv_heads=1, layers=4, ffn=24, vocab=32)
            args = parser().parse_args(
                [
                    "--data",
                    folder,
                    "--output",
                    str(root / "a"),
                    "--device",
                    "cpu",
                    "--batch",
                    "2",
                    "--updates",
                    "4",
                    "--warmup",
                    "1",
                    "--muon-lr",
                    "0.01",
                    "--stop-after",
                    "2",
                ]
            )
            run(args, cfg)
            args.resume = True
            args.switch_after = 3
            args.later_lr = 0.0004
            args.stop_after = 3
            with self.assertRaisesRegex(ValueError, "changed"):
                run(args, cfg)
            args.switch_after = 2
            run(args, cfg)
            state = torch.load(root / "a" / "resume.pt", weights_only=True)
            self.assertEqual([opt["param_groups"][0]["lr"] for opt in state["optimizers"]], [0.01, 0.0004])
            args.stop_after = 0
            args.later_lr = 0.0005
            with self.assertRaisesRegex(ValueError, "changed"):
                run(args, cfg)
            args.later_lr = 0.0004
            run(args, cfg)
            args.output = root / "b"
            args.resume = False
            run(args, cfg)
            a, b = [torch.load(root / name / "model.pt", weights_only=True) for name in ("a", "b")]
            self.assertEqual(a["identity"], b["identity"])
            torch.testing.assert_close(a["model"], b["model"], rtol=0, atol=0)
