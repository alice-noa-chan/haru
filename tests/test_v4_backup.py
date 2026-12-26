import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from haru.v4_backup import install, run, sha256, stops
from haru.v4_pilot import verify_sample


class BackupTest(unittest.TestCase):
    def test_intervals(self):
        self.assertEqual(stops(320, 1280, 640), [640, 1280])
        self.assertEqual(stops(5760, 6104, 320), [6080, 6104])
        for args in [(0, 6105, 320), (0, 100, 0), (1, 1, 320), (0, 640, 333)]:
            with self.assertRaises(ValueError):
                stops(*args)

    def test_partial_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "resume.pt"
            old.write_bytes(b"good")
            new = Path(tmp) / "partial"
            new.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                install(new, old, sha256(old))
            self.assertEqual(old.read_bytes(), b"good")

    def test_recover_on_another_vm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text("{}")
            for split in ["train", "valid"]:
                (root / f"{split}.bin").write_bytes(b"data")
            hashes = verify_sample(root, {})
            calls = []
            files = {}

            def fake(command, **kwargs):
                calls.append(command[1])
                if command[1] == "exec" and "subprocess.run" in kwargs["input"]:
                    compile(kwargs["input"], "remote.py", "exec")
                    step = 320 if "upload" not in calls else 640
                    state = dict(identity=dict(hashes=hashes, seed=1337), completed=step)
                    torch.save(state, root / "resume.pt")
                    (root / "progress.json").write_text(json.dumps([dict(updates=step)]))
                    for name in ["progress.json", "resume.pt"]:
                        files[name] = sha256(root / name)
                    (root / f"checks-{step}.json").write_text(json.dumps(files))
                elif command[1] == "download":
                    Path(command[-1]).write_bytes((root / Path(command[-2]).name).read_bytes())

            with patch("haru.v4_backup.subprocess.run", side_effect=fake):
                run("a", root, root, "wide-muon", 1337, 320, 320)
                self.assertEqual(calls, ["exec", "download", "download", "download"])
                run("b", root, root, "wide-muon", 1337, 640, 320)
                self.assertEqual(calls[4:7], ["exec", "upload", "exec"])
            self.assertEqual(calls.count("upload"), 1)
            self.assertEqual(torch.load(root / "wide-muon-1337/resume.pt", weights_only=True)["completed"], 640)
