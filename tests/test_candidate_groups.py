import unittest
from dataclasses import replace

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateDecoder, CandidateHead, grouped_correction
from haru.candidate_groups import compare
from haru.candidate_trial import collect
from tests.test_reasoning import small_config


class GroupTests(unittest.TestCase):
    def test_both_budgets_survive_empty_groups_and_singletons(self):
        fields = torch.zeros(4, 4, 16)
        fields[1, :, 5] = 1
        fields[2, 0, 9] = 1
        fields[3, :2, 5] = 1
        seen = torch.tensor([[False] * 4, [True] * 4, [True, False, False, False], [True, True, False, False]])
        values = torch.randn(4, 4).log_softmax(-1)
        delta = torch.randn(4, 4, requires_grad=True)
        edits = grouped_correction(values, delta, fields)
        self.assertTrue(edits.isfinite().all())
        for mask in (seen, ~seen):
            torch.testing.assert_close((values.exp() * mask).sum(-1), ((values + edits).exp() * mask).sum(-1))
        edits.sum().backward()
        self.assertTrue(delta.grad.isfinite().all())

    @torch.no_grad()
    def test_sparse_scores_match_grouped_decoder(self):
        torch.manual_seed(51)
        model = CandidateDecoder(Decoder(replace(small_config(), layers=11)), CandidateHead("combined")).eval()
        model.head.edit[-1].weight.normal_()
        rows = torch.randint(0, 32, (5, 22))
        data = collect(model.base, rows)
        result = compare(model.head, data, 21)
        for name, row in result["results"].items():
            logits = model(rows[:, :-1], grouped=name.startswith("grouped"), guard=name.endswith("guard"))
            gold = rows[:, 1:]
            loss = F.cross_entropy(logits.flatten(0, 1), gold.flatten())
            self.assertAlmostEqual(loss.item(), row["nll"], places=5)
            self.assertEqual(int((logits.argmax(-1) == gold).sum()), row["correct"])
