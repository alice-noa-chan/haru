import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from haru.v4_model import Config, Decoder
from haru.v4_pilot import backend_for, parser, read_rows, run


class PilotTest(unittest.TestCase):
    def test_wrong_kernel(self):
        with self.assertRaises(ValueError):
            backend_for(torch.device("cpu"), "flash")
        with self.assertRaises(ValueError):
            backend_for(torch.device("cuda"), "cpu-flash")
        self.assertEqual(backend_for(torch.device("cpu"), "auto"), "math")
        self.assertEqual(backend_for(torch.device("cpu"), "cpu-flash"), "cpu-flash")

    def test_cpu_flash_matches_math_with_grouped_heads_and_recomputation(self):
        torch.manual_seed(1337)
        config = Config(width=32, heads=4, kv_heads=2, ffn=64, vocab=64, layers=4)
        model = Decoder(config, checkpoint_blocks=True).train()
        ids = torch.randint(1, 64, (2, 34))
        ids[0, 23:] = 0

        def gradients(kernel):
            model.zero_grad(set_to_none=True)
            with sdpa_kernel(kernel):
                losses = model.token_losses(ids[:, :-1], ids[:, 1:], chunk=11, pad=0)
                loss = losses.sum() / (ids[:, 1:] != 0).sum()
                loss.backward()
            return losses.detach(), [p.grad for p in model.parameters()]

        expected, reference = gradients(SDPBackend.MATH)
        actual, measured = gradients(SDPBackend.FLASH_ATTENTION)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        for left, right in zip(measured, reference, strict=True):
            torch.testing.assert_close(left, right, rtol=1e-4, atol=1e-6)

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
            args.checkpoint_every = 1
            saved = []
            report = run(args, cfg, on_checkpoint=lambda model, step: saved.append(step))
            self.assertEqual(saved, [1, 2])
            self.assertEqual(report["tokens"], 32)
            state = torch.load(args.output / "model.pt", weights_only=True)
            Decoder(Config(**state["config"])).load_state_dict(state["model"])
            (root / "valid.bin").write_bytes(b"")
            with self.assertRaises(ValueError):
                read_rows(root, meta, "valid")
