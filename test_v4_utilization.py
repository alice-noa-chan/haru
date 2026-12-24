import unittest
from collections import Counter

from haru.v4_data import fit, windows
from haru.v4_utilization import record


class UtilizationTest(unittest.TestCase):
    def test_boundaries_against_real_windows(self):
        texts = ["x" * i for i in [3, 4, 5, 8, 10]]
        tok = fit(texts, 258)
        for length in (4, 8):
            counts = Counter()
            for text in texts:
                record(counts, len(tok.encode(text).ids), length)
            rows = list(windows(tok, texts, length))
            self.assertEqual(counts["possible_targets"], 30)
            self.assertEqual(counts["used_targets"], length * len(rows))
            self.assertEqual(counts["documents_used"], sum(len(text) >= length for text in texts))
            self.assertEqual(counts["final_eos_targets"], sum(row[-1] == tok.token_to_id("<eos>") for row in rows))
