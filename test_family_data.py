import json
import tempfile
import unittest
from pathlib import Path

from haru.prepare_stories import stories, story_rows
from haru.profiles import load_profile, verify_profile_data


class FamilyData(unittest.TestCase):
    def test_balancing_preserves_transitions_and_row_count(self):
        for length in (1, 4, 7, 128):
            for size in range(1, 3 * length + 2):
                tokens = list(range(2, size + 2))
                rows = list(story_rows(tokens, length, 1, 0, balance_tails=True))
                self.assertEqual(len(rows), (size + length - 1) // length)
                transitions = [(a, b) for row in rows for a, b in zip(row, row[1:]) if b]
                self.assertEqual(transitions, list(zip(tokens, tokens[1:] + [1], strict=True)))
                counts = [sum(t != 0 for t in row[1:]) for row in rows]
                self.assertEqual(counts[:-2], [length] * max(0, len(rows) - 2))
                if len(rows) > 1:
                    self.assertLessEqual(abs(counts[-2] - counts[-1]), 1)
        with self.assertRaises(ValueError):
            list(story_rows([2, 1, 3], 4, 1, 0))

    def test_short_and_long_stories_keep_the_last_target(self):
        for size in (1, 3, 4, 5, 9):
            tokens = list(range(2, size + 2))
            rows = list(story_rows(tokens, 4, 1, 0))
            self.assertTrue(all(len(row) == 5 for row in rows))
            self.assertEqual([x for row in rows for x in row[1:] if x], tokens[1:] + [1])
        with self.assertRaises(ValueError):
            list(story_rows([0], 4, 1, 0))

    def test_validation_document_is_excluded_before_tokenization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stories.jsonl"
            path.write_text("\n".join(json.dumps({"text": t}) for t in ["one two", "one    two", "three", "three"]))
            seen = set()
            self.assertEqual(list(stories(path, 1, seen)), ["one two"])
            self.assertEqual(list(stories(path, 4, seen)), ["three"])

    def test_separate_data(self):
        hashes = {"train.bin": "a", "valid.bin": "b", "tokenizer.json": "c"}
        meta = {"profile": "haru", "sha256": hashes, "vocab": 8192, "length": 128, "pad_id": 0}
        verify_profile_data(load_profile("haru"), meta, hashes)
        for other in [dict(meta, profile="sora"), dict(meta, sha256={}), dict(meta, length=0), dict(meta, vocab=1), {}]:
            with self.assertRaises(ValueError):
                verify_profile_data(load_profile("haru"), other, hashes)
        without_pad = meta.copy()
        del without_pad["pad_id"]
        with self.assertRaisesRegex(ValueError, "pad ID"):
            verify_profile_data(load_profile("haru"), without_pad, hashes)
        with self.assertRaises(ValueError):
            verify_profile_data(load_profile("sora"), meta, hashes)
        padded = dict(meta, profile="sora", pad_id=0, keep_endings=True, balance_tails=True)
        verify_profile_data(load_profile("sora"), padded, hashes)
        for invalid in (dict(padded, pad_id=1), dict(padded, keep_endings=False), dict(padded, balance_tails=False)):
            with self.assertRaisesRegex(ValueError, "keep-endings"):
                verify_profile_data(load_profile("sora"), invalid, hashes)
