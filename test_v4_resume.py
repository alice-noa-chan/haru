import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from haru.v4_compare import assess
from haru.v4_model import Config
from haru.v4_pilot import parser, run


class ResumeTest(unittest.TestCase):
    def test_research_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {"length": 8, "vocab": 32}
            for split in ["train", "valid"]:
                meta[split] = {"windows": 8}
                (np.arange(72, dtype="<u2") % 32).tofile(root / f"{split}.bin")
            (root / "manifest.json").write_text(json.dumps(meta))
            cfg = Config(width=16, heads=2, kv_heads=1, layers=4, ffn=24, mode="hunsu", steps=2, vocab=32)
            args = parser().parse_args(
                [
                    "--data",
                    tmp,
                    "--output",
                    str(root / "first"),
                    "--device",
                    "cpu",
                    "--batch",
                    "2",
                    "--updates",
                    "4",
                    "--eval-rows",
                    "4",
                    "--review-every",
                    "2",
                    "--muon-lr",
                    "0.01",
                ]
            )
            first = run(args, cfg)
            args.output = root / "split"
            args.stop_after = 2
            self.assertEqual(run(args, cfg)["status"], "interrupted")
            args.resume = True
            args.lr *= 2
            with self.assertRaisesRegex(ValueError, "changed"):
                run(args, cfg)
            args.lr /= 2
            with self.assertRaisesRegex(ValueError, "already been reached"):
                run(args, cfg)
            args.stop_after = args.updates
            second = run(args, cfg)
            self.assertEqual(first["final_nll"], second["final_nll"])

            def weights(folder):
                return torch.load(root / folder / "model.pt", weights_only=True)["model"]

            torch.testing.assert_close(weights("first"), weights("split"), rtol=0, atol=0)
            rows = np.fromfile(root / "valid.bin", dtype="<u2").reshape(8, 9)
            inputs = (args.output, first["sample_sha256"], rows, torch.device("cpu"), 2, 4, 4)
            self.assertEqual(assess(*inputs)[1]["updates"], 2)
            scores, details = assess(*inputs, final=True)
            self.assertEqual(len(scores), 4)
            self.assertEqual(details["updates"], 4)
            self.assertEqual(details["order"], first["order_sha256"])
