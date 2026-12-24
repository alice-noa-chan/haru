import unittest

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.recall import RecallHead, dense_features, last_logits
from haru.transfer_probe import batch_scores, compare
from test_reasoning import small_config


class TransferTests(unittest.TestCase):
    def test_padded_batch_matches_incremental_prefix_scoring(self):
        base = Decoder(small_config()).eval()
        head = RecallHead(32)
        rows = [([1, 2, 3, 4, 5, 2, 3], 3, 0, 0, 2), ([2, 3, 4], 2, 0, 1, 1)]
        scores = batch_scores(base, {"dense": base.blocks[-2:]}, head, rows)
        for i, (seq, start, *_) in enumerate(rows):
            expected = dict(dense=0.0, protected=0.0)
            for j in range(start, len(seq)):
                ids = torch.tensor([seq[:j]])
                last = torch.tensor([j - 1])
                hidden = dense_features(base, ids)
                draft = last_logits(base, hidden, last)
                review = head(hidden, ids, last, draft, effort="medium")
                for key, logits in [("dense", base(ids)[:, -1]), ("protected", review)]:
                    expected[key] += float(F.log_softmax(logits.detach(), -1)[0, seq[j]])
            for key in expected:
                self.assertAlmostEqual(expected[key], scores[key][i], places=5)

    def test_changed_wrong_answer_is_not_a_fix(self):
        result = compare(np.array([1, 2, 3]), np.array([2, 1, 1]), np.array([1, 1, 2]))
        self.assertEqual(result, dict(correct=1, changed=3, fixes=1, regressions=1))
