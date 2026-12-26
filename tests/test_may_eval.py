import tempfile
import unittest
from pathlib import Path

from haru.may_eval import peer_files
from haru.reasoning_io import digest


class MayEvalTests(unittest.TestCase):
    def test_reject_another_pilot_or_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hashes = {}
            for key in ("once", "repeat", "decision"):
                file = root / f"{key}.pt"
                file.write_bytes(key.encode())
                hashes[key] = digest(file)
            record = dict(
                fit=dict(binding="a", heads={k: hashes[k] for k in ("once", "repeat")}),
                decision=dict(binding="a", peer_sha256=hashes["repeat"], gate_sha256=hashes["decision"]),
            )
            self.assertEqual(peer_files(root, record, "a"), hashes)
            with self.assertRaises(ValueError):
                peer_files(root, record, "b")
            (root / "decision.pt").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                peer_files(root, record, "a")
