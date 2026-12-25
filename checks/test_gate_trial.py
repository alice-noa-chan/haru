import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from checks.gate_retention import SharedPrefix
from checks.gate_scaling import encode, fit, loss
from haru.architecture import Config, Decoder
from haru.architecture.gate_update import load_gate_update


class TestCodec:
    def split(self, prefix, text):
        return [ord(c) - 30 for c in text], len(prefix)


class GateTrialTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(471)
        self.base = Decoder(Config(vocab=96, width=32, heads=4, kv_heads=2, layers=4, ffn=64, context=96))
        self.base.eval().requires_grad_(False)
        self.texts = [p + " " + "a" * 63 for p in ("cc", "d", "fgh", "k", "lmnop")]
        self.data = encode(self.base, TestCodec(), self.texts)

    def test_cached_loss_ignores_padding_and_prompt_tokens(self):
        self.assertEqual(sum(b.characters for b in self.data), 320)
        total = torch.zeros(())
        for text in self.texts:
            ids, start = TestCodec().split(text.partition(" ")[0], text)
            seq = torch.tensor([ids])
            logits = self.base(seq[:, :-1])[0, start - 1 :]
            total += F.cross_entropy(logits, seq[0, start:], reduction="sum")
        torch.testing.assert_close(sum(loss(self.base, batch) for batch in self.data), total)

    def test_reuse_only_matching_prefixes_across_gate_changes(self):
        cached = SharedPrefix(self.base)
        ids = torch.tensor([[3, 5, 7], [5, 7, 9]])
        at = (torch.tensor([0, 1]), torch.tensor([2, 1]))
        before = cached(ids, positions=at)
        torch.testing.assert_close(before, self.base(ids, positions=at))
        fit(self.base, {"text": self.data}, "head", 39, 1)
        after = cached(ids, positions=at)
        torch.testing.assert_close(after, self.base(ids, positions=at))
        self.assertFalse(torch.equal(before, after))
        self.assertEqual(len(cached.batches), 1)
        other = ids.flip(1)
        torch.testing.assert_close(cached(other, positions=at), self.base(other, positions=at))
        self.assertEqual(len(cached.batches), 2)

    def test_update_reloads_and_never_changes_the_frozen_base(self):
        ids = torch.tensor([[5, 2, 7, 9]])
        original = self.base(ids)
        gate = fit(self.base, {"domain": self.data}, "channel", 5, 2)
        expected = self.base(ids)
        self.assertFalse(torch.equal(original, expected))
        self.base.blocks[-1].gate_update = None
        self.assertTrue(torch.equal(original, self.base(ids)))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gate.pt"
            saved = dict(format="last-gate-v1", kind="channel", weights=gate.state_dict(), binding={"id": 4})
            torch.save(saved, path)
            with self.assertRaisesRegex(ValueError, "matching"):
                load_gate_update(self.base, {"id": 5}, path)
            loaded = load_gate_update(self.base, {"id": 4}, path)
            torch.testing.assert_close(loaded.new_cache().step(ids), expected[:, -1])
            with self.assertRaisesRegex(ValueError, "already"):
                load_gate_update(self.base, {"id": 4}, path)
