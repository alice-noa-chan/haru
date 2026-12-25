import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture import Config, Decoder
from haru.inference import generate
from haru.v4_compare import assess, signed_differences


class DenseScaling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72)
        self.cfg = Config(vocab=32, width=32, layers=5, heads=4, kv_heads=2, ffn=48, context=12)
        self.model = Decoder(self.cfg).eval()
        self.ids = torch.randint(1, 32, (2, 12))

    def test_generation_work_and_rollover(self):
        tok = Mock()
        tok.encode.side_effect = lambda _: Mock(ids=[3, 4, 5, 6, 7, 8, 9, 10])
        tok.token_to_id.side_effect = {"<pad>": 0, "<eos>": 1}.get
        tok.decode.side_effect = list
        lengths = []
        self.model.blocks[0].register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
        actual = generate(self.model, tok, "test", 7)
        self.assertEqual(lengths, [8, 1, 1, 1, 1, 12, 12])
        self.assertEqual(actual, generate(self.model, tok, "test", 7, use_cache=False))

    def test_cache_parity_and_bounds(self):
        for full in (False, True):
            model = Decoder(replace(self.cfg, full_rope=full)).eval()
            cache = model.new_cache()
            expected = model(self.ids)
            other = model.new_cache()
            for start, end in [(0, 4), (4, 5), (5, 11), (11, 12)]:
                torch.testing.assert_close(cache.step(self.ids[:, start:end]), expected[:, end - 1])
                if start == 0:
                    with self.assertRaises(ValueError):
                        cache.step(self.ids[:1, 4:5])
                    torch.testing.assert_close(other.step(self.ids[:1, :2]), expected[:1, 1])
            with self.assertRaises(ValueError):
                cache.step(self.ids[:, :1])
            self.assertEqual(cache.storage.numel(), 2 * 5 * 2 * 2 * 12 * 8)
            with self.assertRaises(ValueError):
                model.train().new_cache()
        with self.assertRaises(ValueError):
            Decoder(replace(self.cfg, mode="hunsu")).eval().new_cache()

    def test_original_block_order_and_precision_guard(self):
        model = self.model
        for bypass in (False, True):
            x, rope = model.embed(self.ids)
            for block in model.blocks[:-3]:
                x = block(x, rope)
            if not bypass:
                x = model.blocks[-3](x, rope)
            torch.testing.assert_close(model(self.ids, bypass=bypass), model.readout(x, rope), rtol=0, atol=0)
        cache = model.new_cache()
        cache.step(self.ids[:, :2])
        with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaises(ValueError):
            cache.step(self.ids[:, 2:3])
        self.assertEqual(cache.length, 2)

    def test_comparison_uses_real_targets(self):
        rows = np.array([[2, 4, 3, 5, 1], [4, 1, 0, 0, 0]], dtype="<u2")
        meta = dict(
            config=asdict(self.cfg),
            pad_id=0,
            hashes={},
            eval_rows=0,
            seed=72,
            order="a",
            batch=2,
            lr=0.001,
            muon_lr=0,
            warmup=1,
            review_every=0,
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            torch.save(
                dict(identity=meta, model=self.model.state_dict(), completed=1, elapsed=1, history=[]),
                root / "resume.pt",
            )
            args = (root, {}, rows, torch.device("cpu"), 2, 0, 2)
            losses, _ = assess(*args)
            with self.assertRaises(ValueError):
                assess(*args, expected_pad=-100)
            batch = torch.tensor(rows.astype(np.int64))
            logits = self.model(batch[:, :-1])
            self.assertAlmostEqual(losses[1], F.cross_entropy(logits[1, :1], batch[1, 1:2]).item(), places=5)
            target = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), ignore_index=0)
            summary = signed_differences({"base": losses, "other": [losses[0] - 1, losses[1] + 1]}, "base", [4, 1])
            self.assertAlmostEqual(summary["base"]["nll"], target.item(), places=5)
            self.assertAlmostEqual(summary["other"]["delta"], -0.6)
            self.assertEqual(summary["other"]["fraction_better"], 0.5)
            rows[1, 1] = 0
            with self.assertRaises(ValueError):
                assess(*args)
