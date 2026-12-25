import tempfile
import unittest
from pathlib import Path

import numpy as np

from haru.export_story import FILES, card, check_contents, selected_targets


class StoryReleaseTests(unittest.TestCase):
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
