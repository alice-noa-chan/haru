import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from haru.export_story import FILES, card, check_contents, matched_metric, selected_targets, validation_metrics


class StoryReleaseTests(unittest.TestCase):
    def test_continued_selection_replays_each_shuffle_and_drops_its_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = np.array([[2, 3, 1, 0], [2, 1, 0, 0], [3, 4, 5, 1]], dtype="<u2")
            rows.tofile(root / "train.bin")
            order = np.concatenate([np.random.default_rng(seed).permutation(3)[:2] for seed in [42, 43]])
            digest = hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
            report = dict(seed=42, batch=2, updates=2, monitor={}, continuation={}, order_sha256=digest)
            meta = dict(length=3, train=dict(windows=3))
            for step in (1, 2):
                report["monitor"]["best_update"] = step
                self.assertEqual(selected_targets(root, meta, report), np.count_nonzero(rows[order[: 2 * step], 1:]))
            with self.assertRaisesRegex(ValueError, "order"):
                selected_targets(root, meta, {**report, "order_sha256": "wrong"})

    def test_continued_export_reads_only_the_selected_question_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "best.pt").touch()
            results = dict(
                checkpoint_sha256=hashlib.sha256(b"").hexdigest(),
                selected_update=2,
                profile="haru_large",
                selection=dict(rows=1024, nll=1.8),
                reserved=dict(rows=9078),
            )
            (root / "validation.json").write_text(json.dumps(results))
            questions = {"1": {}, "2": dict(vocab="abc", means=[1.0, 0.0, 0.0, 1.0] * 48)}
            (root / "questions.json").write_text(json.dumps(questions))
            report = dict(
                monitor=dict(best_update=2, best_nll=1.8),
                continuation={},
                product=dict(profile="haru_large"),
                sample_sha256={"tokenizer.json": "abc"},
            )
            self.assertEqual(validation_metrics(root, report)["fact_reversals"]["strict"], 48)

    def test_comparison_must_use_the_same_weights_and_stories(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "comparison.json"
            score = dict(checkpoint_sha256="abc", bits_per_byte=0.4)
            path.write_text(json.dumps(dict(stories=20, continuation_bytes=1024, haru=score)))
            metrics = dict(profile="haru", checkpoint_sha256="abc", reserved=dict(rows=20))
            self.assertEqual(matched_metric(path, metrics)["bits_per_byte"], 0.4)
            for change in (dict(checkpoint_sha256="def"), dict(reserved=dict(rows=21))):
                with self.assertRaises(ValueError):
                    matched_metric(path, {**metrics, **change})

    def test_reject_training_state_and_bad_dataset_id(self):
        with self.assertRaises(ValueError):
            card("haru", "owner/name\nextra: field", {}, {})
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in FILES:
                (folder / name).touch()
            (folder / "resume.pt").touch()
            with self.assertRaises(ValueError):
                check_contents(folder)

    def test_earlier_selection_counts_only_rows_seen(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.array([[2, 3, 1, 0], [2, 1, 0, 0], [3, 4, 5, 1]], dtype="<u2").tofile(root / "train.bin")
            report = dict(seed=42, batch=1, updates=3, monitor=dict(best_update=1))
            meta = dict(length=3, train=dict(windows=3))
            self.assertEqual(selected_targets(root, meta, report), 3)
            report["monitor"]["best_update"] = 3
            self.assertEqual(selected_targets(root, meta, report), 6)
