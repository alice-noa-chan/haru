import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from checks.story_overlap import documents
from checks.story_source import audit
from haru.pack_stories import pack, unique_records, write_rows
from haru.v4_data import fit
from haru.v4_pilot import verify_sample


class PackingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def source(self, texts):
        path = self.root / "source.jsonl"
        data = b"".join(json.dumps(dict(text=t)).encode() + b"\n" for t in texts)
        path.write_bytes(data)
        return path, dict(documents=len(texts), sha256=hashlib.sha256(data).hexdigest())

    def test_exhaustion_checks_source_hash_even_for_duplicates(self):
        with closing(sqlite3.connect(":memory:")) as index:
            index.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY)")
            path, info = self.source(["하나 둘", "하나   둘", "셋"])
            self.assertEqual(list(unique_records(path, info, index)), ["하나 둘", "셋"])
            self.assertEqual(list(unique_records(path, info, index)), [])
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                list(unique_records(path, info, index))
            path, _ = self.source(["하나 둘", "하나 둘", "셋"])
            with self.assertRaisesRegex(ValueError, "changed"):
                list(unique_records(path, info, index))

    def test_round_trip_more_than_one_batch_and_check_target_counts(self):
        tokenizer = fit(["z"], 258)
        texts = [f"{i}번 이야기" for i in range(259)]
        path = self.root / "stories.bin"
        stats = write_rows(path, iter(texts), tokenizer, 8)
        rows = np.fromfile(path, dtype="<u2").reshape(-1, 9)
        self.assertEqual(list(documents(rows, tokenizer)), texts)
        self.assertEqual(stats["tokens"], np.count_nonzero(rows[:, 1:]))
        self.assertEqual(stats["documents"], len(texts))
        self.assertEqual(stats["windows"], len(rows))
        with self.assertRaisesRegex(ValueError, "unique"):
            write_rows(self.root / "empty.bin", iter([]), tokenizer, 8)

    def test_publish_only_after_both_sources_match_the_audit(self):
        pilot = self.root / "pilot"
        pilot.mkdir()
        fit(["z"], 258).save(str(pilot / "tokenizer.json"))
        for name in ("train", "valid"):
            (pilot / f"{name}.bin").write_bytes(b"sample")
        sample = dict(profile="haru", length=8, vocab=258, pad_id=0, sha256=verify_sample(pilot, {}))
        (pilot / "manifest.json").write_text(json.dumps(sample))
        for split, texts in (("train", ["첫째", "첫째", "둘째"]), ("val", ["셋째"])):
            rows = [json.dumps(dict(source="story", split=split, text=text)) for text in texts]
            (self.root / f"story.{split}.jsonl").write_text("\n".join(rows))
        audit_file = self.root / "audit.json"
        audit_file.write_text(json.dumps(audit(self.root, {"기타"})))
        output = self.root / "packed"
        args = self.root, pilot, audit_file, output, "haru", 8
        product = SimpleNamespace(key="haru", config=SimpleNamespace(vocab=258, context=8))
        train = self.root / "story.train.jsonl"
        original = train.read_bytes()
        with patch("haru.pack_stories.load_profile", return_value=product):
            train.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                pack(*args)
            self.assertFalse(output.exists())
            train.write_bytes(original)
            meta = pack(*args)
            self.assertEqual(meta["train"]["duplicates_removed"], 1)
            self.assertEqual(meta["sha256"], verify_sample(output, meta))
            self.assertEqual(meta["sha256"]["tokenizer.json"], sample["sha256"]["tokenizer.json"])
            with self.assertRaises(FileExistsError):
                pack(*args)
