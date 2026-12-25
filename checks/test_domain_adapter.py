import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from checks.domain_comparison import compare
from haru.architecture import Config, Decoder
from haru.domain_adapter import DomainAdapter, attach_adapter, encode, evaluate, fit, fit_gate, windows
from haru.v4_data import fit as fit_tokenizer


class AdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(83)
        self.base = Decoder(Config(vocab=64, width=16, heads=2, kv_heads=1, layers=4, ffn=32, context=64))
        self.base.eval().requires_grad_(False)

    def test_zero_initialization_training_and_frozen_base(self):
        rows = torch.arange(2, 15).repeat(12, 1)
        weight = self.base.embedding.weight
        saved = weight.clone()
        encoded = encode(self.base, rows)
        before = evaluate(encoded, weight)
        for gated in (False, True):
            torch.testing.assert_close(evaluate(encoded, weight, DomainAdapter(16, gated=gated)), before)
        adapter = fit(encoded, weight, 20, 9)
        self.assertLess(evaluate(encoded, weight, adapter).mean(), before.mean())
        torch.testing.assert_close(saved, weight)
        self.assertTrue(all(p.grad is None for p in self.base.parameters()))
        with self.assertRaises(ValueError):
            fit(encoded, weight.clone().requires_grad_(True), 1, 9)

    def test_gate_distinguishes_domains_and_checks_labels(self):
        general = torch.arange(64) >= 16
        states = torch.where(general[:, None, None], 1.0, -1.0).expand(64, 16, 16)
        gate = fit_gate(states, general, 83)
        scores = gate(states).sigmoid()
        self.assertGreater(scores[general].mean(), scores[~general].mean())
        with self.assertRaises(ValueError):
            fit_gate(states, general[:5], 83)
        with self.assertRaises(ValueError):
            fit_gate(states, torch.zeros_like(general), 83)

    def test_weight_binding_cached_output_and_duplicate_attachment(self):
        ids = torch.tensor([[2, 3, 4, 8]])
        original = self.base(ids)
        adapter = DomainAdapter(16, gated=True)
        with torch.no_grad():
            adapter.up.bias.fill_(0.5)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "adapter.pt"
            binding = {"a": 1}
            torch.save(dict(binding=binding, format="domain-gated-v1", adapter=adapter.state_dict()), path)
            with self.assertRaisesRegex(ValueError, "matching"):
                attach_adapter(self.base, path, {"a": 2})
            model = attach_adapter(self.base, path, binding)
            with self.assertRaisesRegex(ValueError, "only once"):
                attach_adapter(model, path, binding)
        self.assertFalse(torch.allclose(original, model(ids)))
        cache = model.new_cache(capacity=4)
        cache.step(ids[:, :2])
        torch.testing.assert_close(cache.step(ids[:, 2:]), model(ids)[:, -1], atol=1e-6, rtol=1e-5)

    def test_document_and_window_deduplication_across_splits(self):
        tok = fit_tokenizer(["abc"], 258)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("train", "val"):
                (root / f"story.{split}.jsonl").write_text(
                    json.dumps(dict(text="abcdefghij", split=split)), encoding="utf-8"
                )
            rng, seen = random.Random(4), set()
            self.assertEqual(windows(root, "story", "val", tok, 1, 4, rng, seen).shape, (1, 5))
            with self.assertRaisesRegex(ValueError, "Too few"):
                windows(root, "story", "train", tok, 1, 4, rng, seen)
            with self.assertRaisesRegex(ValueError, "same base"):
                compare(dict(weights_sha256="new"), dict(weights_sha256="old"))
