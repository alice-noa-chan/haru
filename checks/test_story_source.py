import json
import tempfile
import unicodedata
import unittest
from pathlib import Path

from checks.story_source import audit


class SourceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name)

    def write(self, split, texts):
        rows = [json.dumps(dict(text=text, source="story", split=split)) for text in texts]
        (self.source / f"story.{split}.jsonl").write_text("\n".join(rows), encoding="utf-8")

    def test_cross_split_duplicate_reserved_token_and_prompt(self):
        self.write("val", ["아기 고래", "아기고래"])
        self.write("train", [unicodedata.normalize("NFD", "아기 고래"), " ", "<pad>", "작은 별이 반짝여요."])
        result = audit(self.source, {"별이반짝여요"})
        self.assertFalse(result["clean"])
        self.assertEqual(result["val"]["repeated_validation"], 1)
        for field in ("repeated_validation", "reserved", "empty", "affected_documents"):
            self.assertEqual(result["train"][field], 1)

    def test_only_training_and_validation_are_needed(self):
        self.write("val", ["two"])
        self.write("train", ["one"])
        self.assertTrue(audit(self.source, {"other"})["clean"])
        self.write("train", [])
        with self.assertRaisesRegex(ValueError, "No story"):
            audit(self.source, set())
        self.write("train", [None])
        with self.assertRaisesRegex(ValueError, "line 1"):
            audit(self.source, set())
