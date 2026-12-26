import unittest

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.intervention import Decision
from haru.gate_cache import context_states
from haru.gate_transfer import actions, batch_scores, subset
from haru.transfer_probe import sample_indices
from tests.test_gate_cache import tiny_reader
from tests.test_reasoning import small_config


class TransferTests(unittest.TestCase):
    def test_disjoint_indices(self):
        for key, n in (("ARC-Easy", 570), ("piqa", 1838)):
            previous = set(sample_indices(n, 128)) | set(sample_indices(n, 128, True))
            self.assertEqual(len(previous | set(subset(key, n, 160))), 416)
        for key, n in (("ARC-Easy", 570), ("piqa", 1838), ("ARC-Challenge", 299), ("data", 10042)):
            confirm = set(subset(key, n, 128, confirm=True))
            self.assertEqual(len(confirm | set(subset(key, n, 160))), 288)
            if key in ("ARC-Easy", "piqa"):
                for earlier in (False, True):
                    self.assertFalse(confirm.intersection(sample_indices(n, 128, earlier)))

    @torch.no_grad()
    def test_actions_do_not_see_future_answers(self):
        base = Decoder(small_config()).eval()
        reader = tiny_reader()
        gates = {"before": (Decision(32, "prior"), 0.5, False), "with_context": (Decision(64), 0.4, True)}
        rows = [([3, 4, 5, 7, 3, 3, 1], 2, 0, 0, 1), ([3, 6, 8], 1, 0, 1, 2)]
        totals, tokens = batch_scores(base, reader, gates, rows)
        self.assertEqual(tokens, 7)
        for index, (seq, start, *_) in enumerate(rows):
            sums = {k: 0.0 for k in totals}
            for end in range(start, len(seq)):
                ids = torch.tensor([seq[:end]])
                hidden, context = context_states(base, ids)
                draft = base(ids)[:, -1]
                features, edit = reader(hidden[:, -1], ids, torch.tensor([end - 1]), draft)
                for name, choice in actions(gates, features, context[:, -1], reader.cutoff).items():
                    score = edit if choice.item() else draft
                    sums[name] += float(F.log_softmax(score, 1)[0, seq[end]])
            for key, value in sums.items():
                self.assertAlmostEqual(value, float(totals[key][0][index]), places=5)
