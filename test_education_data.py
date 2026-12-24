import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from haru.education_data import prior_windows, seed_filter, selected
from haru.recent_data import recent_records
from haru.v4_corpus import Filter, PromptIndex


class EducationTests(unittest.TestCase):
    def test_skip_prefix_and_apply_both_score_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.parquet"
            row = dict(
                text="example",
                url="https://example.org/a",
                dump="sample",
                language="en",
                int_score=4,
                language_score=0.9,
            )
            rows = [row] * 513 + [dict(row, int_score=3), dict(row, language_score=0.89), dict(row, text="end")]
            pq.write_table(pa.Table.from_pylist(rows), path)
            counts = Counter()
            self.assertEqual([r["text"] for r in selected(path, 513, counts)], ["end"])
            self.assertEqual(counts, {"sample": 1})
            with self.assertRaises(ValueError):
                list(recent_records([dict(row, lang="en", crawl_date="2025-01-01")]))

    def test_replay_and_reference_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            paths = [p / "one.jsonl", p / "two.jsonl"]
            for i, f in enumerate(paths):
                f.write_text(json.dumps(dict(lang="en", text=(f"content{i} ") * 60)) + "\n", encoding="utf8")
            guard = Filter(PromptIndex())
            self.assertEqual(seed_filter(guard, *paths, {"accepted": 2}), 1)
            self.assertIsNone(guard.accept("content1 " * 60))
            with self.assertRaises(ValueError):
                seed_filter(Filter(PromptIndex()), *paths, {"accepted": 4})
            (p / "train.bin").write_bytes(b"partial")
            with self.assertRaises(ValueError):
                prior_windows(p, set())
