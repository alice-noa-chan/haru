import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from checks.release_validation import load_run, metric
from checks.student_story import TEACHER_SHA
from haru.architecture import Config, Decoder


class ValidationTests(unittest.TestCase):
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
