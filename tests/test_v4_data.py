import json
import tempfile
import unittest
from pathlib import Path

from haru.v4_data import documents, fit, split_documents, windows


class CorpusTest(unittest.TestCase):
    def test_evaluation_only_documents_cannot_enter_the_pilot(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                dict(text="held out", lang="en", split="eval_only"),
                dict(text="standard", lang="en", split="train"),
                dict(text="legacy", lang="en"),
            ]
            path = root / "data.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            self.assertEqual(list(documents(path)), ["standard", "legacy"])
            parquet = path.with_suffix(".parquet")
            pq.write_table(pa.Table.from_pylist(rows), parquet)
            self.assertEqual(list(documents(parquet)), ["standard", "legacy"])
            pq.write_table(pa.table({"text": ["unmarked"]}), parquet)
            self.assertEqual(list(documents(parquet)), ["unmarked"])

    def test_split(self):
        a, b = split_documents([["Example text", " EXAMPLE  text "], ["other", "", "ignored"]], 2)
        self.assertCountEqual(a + b, ["Example text", "other"])
        self.assertEqual((a, b), split_documents([["Example text", "other"]], 2))

    def test_windows(self):
        tok = fit(["abc1234", "def"], 258)
        self.assertEqual(tok.decode(tok.encode("Hi 3!").ids), "Hi 3!")
        rows = list(windows(tok, ["abc", "def"], 3))
        self.assertEqual([tok.decode(row) for row in rows], ["abc", "def"])
        self.assertTrue(all(row[-1] == 1 for row in rows))
