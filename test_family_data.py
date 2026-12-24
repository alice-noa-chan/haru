import json
import tempfile
import unittest
from pathlib import Path

from haru.prepare_stories import stories
from haru.profiles import load_profile, verify_profile_data


class FamilyData(unittest.TestCase):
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
