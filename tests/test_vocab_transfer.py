import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.intervention import Decision
from haru.vocab_transfer import VocabReview, batch_scores, states
from tests.test_gate_cache import tiny_reader
from tests.test_reasoning import small_config


class VocabScoringTests(unittest.TestCase):
    @torch.no_grad()
    def test_action_extremes_and_prefix(self):
        model = Decoder(small_config()).eval()
        head = VocabReview(32)
        head.edit[-1].weight.normal_(0, 0.1)
        readers = {"middle": head, "copy": tiny_reader()}
        policies = {
            (k, i): (Decision(32), cutoff)
            for k, a, b in (("middle", 1, 3), ("copy", 233, 997))
            for i, cutoff in ((a, 0.0), (b, 1.0))
        }
        rows = [([2, 4, 6, 1, 7, 3], 2, 0, 0, 1), ([1, 3, 2], 2, 0, 1, 1)]
        scores, count = batch_scores(model, readers, policies, rows)
        self.assertEqual(count, 5)
        for key, ref in (
            ("middle_gated_1", "middle_quarter"),
            ("middle_gated_3", "dense"),
            ("copy_gated_233", "copy_quarter"),
            ("copy_gated_997", "dense"),
        ):
            torch.testing.assert_close(scores[key][0], scores[ref][0])
        for i, (seq, start, *_) in enumerate(rows):
            value = 0.0
            for end in range(start, len(seq)):
                final, early = states(model, torch.tensor([seq[:end]]))
                value += float(head(final[:, -1], early[:, -1], model.embedding.weight).log_softmax(1)[0, seq[end]])
            self.assertAlmostEqual(value, float(scores["middle_full"][0][i]), places=5)
