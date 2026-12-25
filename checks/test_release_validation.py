import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from checks.continue_large import PARENT
from checks.release_validation import expected_updates, load_run, metric
from checks.student_story import TEACHER_SHA
from haru.architecture import Config, Decoder


class ValidationTests(unittest.TestCase):
    @patch("checks.release_validation.selected")
    def test_continuation_has_its_own_folder_but_uses_large_data(self, selected):
        selected.return_value = (None, {}, {})
        with self.assertRaisesRegex(ValueError, "interchange"):
            load_run("haru_large_epoch3")
        selected.return_value = (None, {}, {"continuation": {}})
        with self.assertRaisesRegex(ValueError, "interchange"):
            load_run("haru_large")
        _, _, _, root, folder = load_run("haru_large_epoch3")
        self.assertEqual(selected.call_args.args, ("haru_large", root, folder))
        self.assertEqual(root.name, "haru-screened")
        self.assertEqual(folder.name, "haru_large-epoch3")

    def test_continuation_is_bound_to_the_original_single_pass(self):
        parent = dict(parent_sha256=PARENT, previous_updates=3, extra_passes=2, gate="channel")
        record = dict(continuation=parent)
        self.assertEqual(expected_updates("haru_large", 193, {}, {}), 3)
        self.assertEqual(expected_updates("haru_large", 193, record, record), 6)
        with self.assertRaisesRegex(ValueError, "differs"):
            expected_updates("haru_large", 193, {}, record)
        for profile, rows in (("haru", 193), ("haru_large", 256)):
            with self.assertRaisesRegex(ValueError, "origin"):
                expected_updates(profile, rows, record, record)

    @patch("checks.release_validation.selected")
    def test_student_cannot_replace_the_ordinary_model(self, selected):
        selected.return_value = (None, {}, {})
        with self.assertRaisesRegex(ValueError, "interchange"):
            load_run("haru_student")
        selected.return_value = (None, {}, {"distillation": {"teacher_sha256": TEACHER_SHA}})
        with self.assertRaisesRegex(ValueError, "interchange"):
            load_run("haru")
        _, _, _, root, folder = load_run("haru_student")
        self.assertEqual(root.name, "haru-v4-screened")
        self.assertEqual(folder.name, "haru-student")
        self.assertEqual(selected.call_args.args[0], "haru")

    def test_weight_by_non_pad_labels_even_with_uneven_batches(self):
        rows = np.array([[3, 4, 5, 1, 0], [7, 1, 0, 0, 0], [2, 3, 4, 5, 1]], dtype="<u2")
        model = Decoder(Config(width=32, heads=4, kv_heads=2, vocab=16, ffn=64, layers=4)).eval()
        ids = torch.tensor(rows, dtype=torch.long)
        expected = F.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten(), ignore_index=0)
        actual = metric(model, rows, 2)
        self.assertEqual(actual["targets"], 8)
        self.assertAlmostEqual(actual["nll"], float(expected.detach()), places=5)
        with self.assertRaises(ValueError):
            metric(model, rows[:0])
