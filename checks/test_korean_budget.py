import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path

from checks.korean_budget import estimate, sample, summarize


class BudgetTests(unittest.TestCase):
    def test_row_estimate_rounds_each_document_up_and_tracks_long_samples(self):
        result = summarize([1, 256, 257, 2048, 2049], 5)
        self.assertEqual(result["rows_256"]["total"], 21)
        self.assertEqual(result["sample_over_2048"], 1)

    def test_population_total_and_standard_error(self):
        self.assertEqual(estimate([2, 4], 4), dict(total=12, standard_error=3))
        self.assertEqual(estimate([-4, 2], 2), dict(total=-2, standard_error=0))
        self.assertEqual(estimate([8], 1), dict(total=8, standard_error=0))
        with self.assertRaises(ValueError):
            estimate([4], 2)

    def test_sampling_does_not_ignore_unsampled_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data"
            rows = [json.dumps({"text": str(i)}) for i in range(30)]
            path.write_bytes("\n".join(rows).encode())
            info = dict(documents=30, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            texts = sample(path, info, 8, random.Random(7))
            self.assertEqual(len(set(texts)), 8)
            self.assertEqual(texts, sample(path, info, 8, random.Random(7)))
            i = next(n for n in range(30) if str(n) not in texts)
            rows[i] = json.dumps({"text": "changed"})
            path.write_bytes("\n".join(rows).encode())
            with self.assertRaisesRegex(ValueError, "changed"):
                sample(path, info, 8, random.Random(7))
