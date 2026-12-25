import hashlib
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np

from checks.story_overlap import documents
from haru.pack_stories import unique_records, write_rows
from haru.v4_data import fit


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
