import tempfile
import unittest
from pathlib import Path

import torch

from haru.architecture import Config, Decoder
from haru.architecture.gate_update import GateUpdate
from haru.story_hub import PROMPTS, verify_files, write_files
from haru.v4_data import fit


class HubFileTests(unittest.TestCase):
    def test_offline_round_trip_keeps_a_trained_final_channel_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tok = fit(PROMPTS, 280)
            source = root / "source.json"
            tok.save(str(source))
            torch.manual_seed(33)
            model = Decoder(Config(width=32, heads=4, kv_heads=2, ffn=64, layers=4, vocab=280, context=256))
            update = GateUpdate(model.cfg, "channel")
            with torch.no_grad():
                update.project[-1].weight.normal_(std=0.2)
            model.blocks[-1].gate_update = update
            output = root / "gated"
            write_files(model, source, output)
            self.assertEqual(verify_files(model, source, output)["tensors"], 36)

    def test_offline_export_keeps_tokenizer_and_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tok = fit(PROMPTS, 280)
            tok.save(str(root / "source.json"))
            torch.manual_seed(57)
            model = Decoder(Config(width=32, heads=4, kv_heads=2, ffn=64, layers=4, vocab=280, context=256))
            output = root / "hf_test"
            write_files(model, root / "source.json", output)
            self.assertEqual((output / "tokenizer.json").read_bytes(), (root / "source.json").read_bytes())
            self.assertEqual(verify_files(model, root / "source.json", output)["tensors"], 34)
            self.assertFalse(list(output.glob("*.pt")))
            with torch.no_grad():
                model.embedding.weight[0, 0] += 1
            with self.assertRaisesRegex(ValueError, "Changed tensor"):
                verify_files(model, root / "source.json", output)
