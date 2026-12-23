import unittest

import torch

from haru.v4_audit import count_edits


class EditCounts(unittest.TestCase):
    def test_directions_and_unchanged_predictions(self):
        correct = torch.tensor([1.0, 0.0])
        wrong = correct.flip(0)
        full = torch.stack([correct, correct, wrong, wrong])
        draft = torch.stack([correct, wrong, correct, wrong])
        counts = count_edits(full, draft, torch.zeros(4), torch.zeros(4, dtype=torch.long))
        self.assertEqual(counts.tolist(), [2, 2, 1, 1, 2, 4])
