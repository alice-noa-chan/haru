import json
import tempfile
import unittest
from pathlib import Path

from checks.korean_sources import audit


class KoreanSourceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, source, split, texts):
        path = self.root / f"{source}.{split}.jsonl"
        label = "program_rules" if source == "rules" else source
        path.write_text("\n".join(json.dumps(dict(text=t, split=split, source=label)) for t in texts))

    def test_any_validation_copy_takes_priority_over_every_training_source(self):
        self.write("story", "val", ["하나"])
        self.write("rules", "val", ["둘", "하 나"])
        self.write("story", "train", ["둘", "셋", "셋"])
        self.write("rules", "train", ["둘", "셋", " <eos> ", "작은 새가 날았어요."])
        result = audit(self.root, {"작은새"}, ("story", "rules"))
        self.assertFalse(result["clean"])
        self.assertEqual(result["val"]["rules"]["copies_of"], {"val/story": 1})
        for data in result["train"].values():
            self.assertEqual(data["copies_of"], {"val/rules": 1, "train/story": 1})
            self.assertEqual(data["repeated_validation"], 1)
        self.assertEqual(result["train"]["rules"]["affected_documents"], 1)
        self.assertEqual(result["train"]["rules"]["reserved"], 1)

    def test_wrong_role_is_rejected_and_no_test_set_is_needed(self):
        self.write("wiki", "val", ["one"])
        self.write("wiki", "train", ["two"])
        self.assertTrue(audit(self.root, {"absent"}, ["wiki"])["clean"])
        path = self.root / "wiki.train.jsonl"
        path.write_bytes((self.root / "wiki.val.jsonl").read_bytes())
        with self.assertRaisesRegex(ValueError, "line 1"):
            audit(self.root, {"absent"}, ["wiki"])

    def test_alternate_rules_must_still_pass_cross_source_checks(self):
        self.write("story", "train", ["노래"])
        self.write("story", "val", ["무지개"])
        overlay = self.root / "overlay"
        overlay.mkdir()
        for split, text in (("val", "기차"), ("train", "무 지 개")):
            record = dict(source="program_rules", split=split, text=text)
            (overlay / f"rules.{split}.jsonl").write_text(json.dumps(record))
        result = audit(self.root, {"없음"}, ("story", "rules"), rules=overlay)
        self.assertEqual(result["train"]["rules"]["copies_of"], {"val/story": 1})
        self.assertFalse(result["clean"])
