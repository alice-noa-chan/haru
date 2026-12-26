import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.peer_gate import PeerGate
from haru.inference import add_review_options, review_options
from haru.reasoning_io import digest, load_peer_decoder
from tests.test_reasoning import small_config


class LoadingTests(unittest.TestCase):
    def test_require_matching_base_and_peer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = Decoder(small_config())
            binding = {"id": 1}
            peer = Peer(base, channels=16)
            path = root / "repeat.pt"
            torch.save(dict(binding=binding, mode="repeat", peer=peer.state_dict()), path)
            torch.save(
                dict(binding=binding, peer_sha256=digest(path), gate=PeerGate().state_dict()), root / "decision.pt"
            )
            model = load_peer_decoder(base, binding, root, channels=16)
            self.assertFalse(model.training)
            with self.assertRaises(ValueError):
                load_peer_decoder(base, {"id": 2}, root, channels=16)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_peer_decoder(base, binding, root, channels=16)

    def test_flags_do_not_stack(self):
        p = argparse.ArgumentParser()
        add_review_options(p)
        args = p.parse_args(["--effort", "medium"])
        args.peer = "weights"
        args.profile = "sora"
        p.error = Mock(side_effect=ValueError)
        self.assertEqual(review_options(p, args), {"effort": "medium"})
        for k, v in (
            ("profile", "haru"),
            ("adaptive", True),
            ("context_head", "file"),
            ("links", "file"),
            ("review", "file"),
            ("path", "loop"),
        ):
            with self.assertRaises(ValueError):
                review_options(p, argparse.Namespace(**{**vars(args), k: v}))
