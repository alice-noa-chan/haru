import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from configuration_haru_v4 import HaruV4Config
from haru.architecture import Config, Decoder
from modeling_haru_v4 import HaruV4ForCausalLM


class StoryModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        self.original = Decoder(Config(width=64, layers=4, vocab=72, heads=4, kv_heads=2, ffn=112, context=48)).eval()
        cfg = HaruV4Config(
            vocab_size=72,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=112,
            max_position_embeddings=48,
        )
        self.model = HaruV4ForCausalLM(cfg).eval()
        self.model.load_state_dict(self.original.state_dict(), strict=True)
        self.ids = torch.randint(2, 72, (2, 11))

    def test_full_logits_cache_and_padding(self):
        original = self.original(self.ids)
        torch.testing.assert_close(self.model(self.ids).logits, original)
        prefix = self.model(self.ids[:, :6])
        tail = self.model(self.ids[:, 6:], past_key_values=prefix.past_key_values)
        torch.testing.assert_close(tail.logits, original[:, 6:])
        mask = torch.ones_like(self.ids)
        mask[0, :3] = 0
        batched = self.model(self.ids, attention_mask=mask)
        torch.testing.assert_close(batched.logits[0, 3:], self.original(self.ids[0:1, 3:])[0])
        single = self.model(self.ids[0:1, 3:], use_cache=False).logits
        torch.testing.assert_close(single[0, -1], batched.logits[0, -1])
        with self.assertRaises(ValueError):
            self.model(torch.ones(1, 49, dtype=torch.long))

    def test_labels_and_generation(self):
        expected = F.cross_entropy(self.original(self.ids)[:, :-1].reshape(-1, 72), self.ids[:, 1:].flatten())
        torch.testing.assert_close(self.model(self.ids, labels=self.ids).loss, expected)
        for cached in (True, False):
            generated = self.model.generate(self.ids, max_new_tokens=5, do_sample=False, use_cache=cached)
            self.assertTrue(torch.equal(generated[:, 11], self.original(self.ids)[:, -1].argmax(-1)))

    def test_auto_model_works_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "haru_v4"
            self.model.save_pretrained(path, safe_serialization=True)
            loaded = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, trust_remote_code=True).eval()
            torch.testing.assert_close(loaded(self.ids).logits, self.original(self.ids))
            self.assertTrue(
                torch.equal(
                    loaded.generate(self.ids, max_new_tokens=4), self.model.generate(self.ids, max_new_tokens=4)
                )
            )
