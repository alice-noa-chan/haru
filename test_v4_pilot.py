import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from haru.v4_model import Config, Decoder
from haru.v4_pilot import backend_for, parser, read_rows, run


class PilotTest(unittest.TestCase):
    def test_wrong_kernel(self):
        with self.assertRaises(ValueError):
            backend_for(torch.device("cpu"), "flash")

    def test_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = {"length": 8, "vocab": 32}
            for name in ["train", "valid"]:
                meta[name] = {"windows": 4}
                (np.arange(36, dtype="<u2") % 32).tofile(root / (name + ".bin"))
            (root / "manifest.json").write_text(json.dumps(meta))
            args = parser().parse_args(
                ["--data", tmp, "--output", str(root / "out"), "--batch", "2", "--updates", "2", "--device", "cpu"]
            )
            cfg = Config(width=16, heads=2, kv_heads=1, ffn=24, vocab=32, layers=4, mode="hunsu", steps=2)
            report = run(args, cfg)
            self.assertEqual(report["tokens"], 32)
            state = torch.load(args.output / "model.pt", weights_only=True)
            Decoder(Config(**state["config"])).load_state_dict(state["model"])
            (root / "valid.bin").write_bytes(b"")
            with self.assertRaises(ValueError):
                read_rows(root, meta, "valid")
