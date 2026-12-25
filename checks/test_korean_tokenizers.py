import json
import tempfile
import unittest
from pathlib import Path

from checks.korean_sources import SOURCES
from checks.korean_tokenizers import measure, training, validation
from checks.story_overlap import PromptIndex
from haru.v4_data import fit


class TokenizerTrialTests(unittest.TestCase):
    def test_unmeasured_validation_records_are_excluded_across_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for source in SOURCES:
                label = "program_rules" if source == "rules" else source
                rows = [dict(source=label, split="val", text=t) for t in (source, "비밀")]
                (root / f"{source}.val.jsonl").write_text("\n".join(map(json.dumps, rows)))
            rows = [
                dict(source="story", split="train", text=t) for t in ("비 밀", "<pad>", "문제", "가나", "가나", "다라")
            ]
            (root / "story.train.jsonl").write_text("\n".join(map(json.dumps, rows)))
            index = PromptIndex({"문제"})
            reserved, held = validation(root, index, 1)
            self.assertEqual(held["story"], ["story"])
            self.assertEqual(training(root, index, reserved, {"story": 4}), {"story": ["가나", "다라"]})
            with self.assertRaisesRegex(ValueError, "Not enough"):
                training(root, index, reserved, {"story": 5})

    def test_round_trip_and_row_count_include_partial_last_rows(self):
        result = measure(fit(["z"], 258), ["가", "a" * 256, "b" * 257])
        self.assertEqual(result["tokens"], 516)
        self.assertEqual(result["rows_256"], 4)
