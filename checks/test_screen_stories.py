import hashlib
import tempfile
import unittest
from pathlib import Path

from checks.screen_stories import reasons, scan


class ScreenTests(unittest.TestCase):
    def test_flags_can_overlap(self):
        self.assertEqual(list(reasons("우리는 집에 갔어요.", [])), [])
        self.assertEqual(list(reasons("Hello 010 1234 5678", [])), ["contact_or_identifier", "language"])
        self.assertEqual(list(reasons("도박을 멈춰요", ["멈춰요"])), ["sensitive_term", "writing_prompt"])

    def test_indices_match_audited_order(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows"
            path.write_text('{"text":"하루"}\n{"text":"www.example.org"}\n', encoding="utf-8")
            expected = dict(documents=2, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(scan(path, expected, [])["excluded"], [1])
            with self.assertRaises(ValueError):
                scan(path, dict(expected, documents=3), [])
