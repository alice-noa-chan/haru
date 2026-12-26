import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.stopping import JointPeerDecoder
from haru.paired_generate import load_calibrated
from haru.reasoning_io import digest
from tests.test_reasoning import small_config


class LoaderTests(unittest.TestCase):
    def test_bind_all_three_files(self):
        config = replace(small_config(), ffn=192)
        base = Decoder(config)
        model = JointPeerDecoder(base, Peer(base))
        profile = Mock()
        profile.identity.return_value = {"name": "test"}
        profile.build.side_effect = lambda: Decoder(config)
        with tempfile.TemporaryDirectory() as tmp, patch("haru.paired_generate.load_profile", return_value=profile):
            root = Path(tmp)
            tok = root / "tokenizer"
            tok.write_bytes(b"tokenizer")
            path = root / "model.pt"
            torch.save(dict(info={}, base=base.state_dict(), peer=model.peer.state_dict()), path)
            rules = root / "rules.pt"
            torch.save(dict(model=digest(path), rules=model.rules.state_dict()), rules)
            report = dict(
                product=profile.identity(),
                training=dict(sha256=digest(path), info={}),
                rules=digest(rules),
                tokenizer=digest(tok),
            )
            (root / "evaluation.json").write_text(json.dumps(report), encoding="utf8")
            restored = load_calibrated(root, tok)
            ids = torch.tensor([[1, 2, 3]])
            torch.testing.assert_close(restored(ids, effort="medium"), model(ids, effort="medium"))
            for file in (path, rules, tok):
                data = file.read_bytes()
                file.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    load_calibrated(root, tok)
                file.write_bytes(data)
