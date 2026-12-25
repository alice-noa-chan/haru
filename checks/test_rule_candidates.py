import json
import tempfile
import unittest
from pathlib import Path

from haru.rule_candidates import build, corrections, repair


def record(prompt, answer, split="train"):
    return dict(
        prompt=prompt,
        answer=answer,
        text=prompt + answer,
        source="program_rules",
        split=split,
        task="location",
        messages=[dict(role="user", content=prompt), dict(role="assistant", content=answer)],
    )


class CandidateTests(unittest.TestCase):
    def test_particles_change_only_on_known_full_words_and_leave_answers_intact(self):
        row = record("하윤가 사과이 연필로 상자로 책을 열쇠을 지우는 사과입니다. ", "사과")
        fixed = repair(row, "train", corrections("train"))
        self.assertEqual(fixed["prompt"], "하윤이 사과가 연필로 상자로 책을 열쇠를 지우는 사과입니다. ")
        self.assertEqual(fixed["text"], fixed["prompt"] + row["answer"])
        self.assertEqual(fixed["messages"][0]["content"], fixed["prompt"])
        self.assertEqual(repair(fixed, "train", corrections("train")), fixed)
        self.assertEqual(corrections("val")["책장로"], "책장으로")
        with self.assertRaisesRegex(ValueError, "fields"):
            repair(dict(row, text="wrong"), "train", corrections("train"))

    def test_validation_wins_and_conflicts_abort_without_publishing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "new"
            (root / "rules.val.jsonl").write_text(json.dumps(record("하나", "책", "val")))
            train = root / "rules.train.jsonl"
            train.write_text(json.dumps(record("하 나", "컵")))
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                build(root, output)
            self.assertFalse(output.exists())
            train.write_text("\n".join(json.dumps(record(p, "책")) for p in ("하 나", "사과이", "사과가")))
            original = train.read_bytes()
            report = build(root, output)
            self.assertEqual(report["train"]["kept"], 1)
            self.assertEqual(report["train"]["duplicates"], 2)
            self.assertEqual(original, train.read_bytes())
            with self.assertRaises(FileExistsError):
                build(root, output)
