import json
import tempfile
import unittest
from pathlib import Path

from haru.prepare_stories import stories, story_rows
from haru.profiles import load_profile, verify_profile_data


class FamilyData(unittest.TestCase):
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
        meta = {"profile": "haru", "sha256": hashes}
        verify_profile_data(load_profile("haru"), meta, hashes)
        for other in [dict(meta, profile="sora"), dict(meta, sha256={}), {}]:
            with self.assertRaises(ValueError):
                verify_profile_data(load_profile("haru"), other, hashes)
        with self.assertRaises(ValueError):
            verify_profile_data(load_profile("sora"), meta, hashes)
