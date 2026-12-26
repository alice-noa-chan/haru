import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from haru.architecture import Decoder
from haru.architecture.reasoning import ReasoningDecoder
from haru.hub_inference import checked_file, load_reviewer
from haru.reasoning_io import digest
from tests.test_reasoning import small_config


class ReleaseTests(unittest.TestCase):
    def test_checksum_and_repository_are_bound_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            path.write_bytes(b"ok")
            with patch("haru.hub_inference.hf_hub_download", return_value=str(path)) as get:
                local = Path(tmp) / "haru_4"
                local.mkdir()
                (local / path.name).write_bytes(b"ok")
                self.assertEqual(checked_file("haru_4", path.name, digest(path), Path(tmp)), local / path.name)
                get.assert_not_called()
                self.assertEqual(checked_file("haru_4", path.name, digest(path)), path)
                get.assert_called_once_with("alice-noa-chan/haru_4", path.name)
                with self.assertRaisesRegex(ValueError, "checksum"):
                    checked_file("haru_4", path.name, "bad")

    def test_round_trip_and_wrong_base(self):
        torch.manual_seed(14)
        original = ReasoningDecoder(Decoder(small_config())).eval()
        ids = torch.tensor([[2, 5, 6]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.safetensors"
            weights = {k: v for k, v in original.state_dict().items() if not k.startswith("base.")}
            save_file(weights, path, metadata={"base_sha256": "abc"})
            with self.assertRaisesRegex(ValueError, "different base"):
                load_reviewer(original.base, path, "wrong", 20_000_000)
            restored = load_reviewer(original.base, path, "abc", 20_000_000)
            for level in ("none", "low", "xhigh"):
                torch.testing.assert_close(original(ids, effort=level), restored(ids, effort=level), rtol=0, atol=0)
            del weights["phase"]
            save_file(weights, path, metadata={"base_sha256": "abc"})
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                load_reviewer(original.base, path, "abc", 20_000_000)
