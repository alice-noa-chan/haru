import unittest
from dataclasses import replace

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateHead
from haru.architecture.value import ValueDecoder, ValueReview
from haru.candidate_trial import collect
from haru.value_trial import evaluate, fit, fit_scale, realized
from tests.test_reasoning import small_config


class ValueTrialTests(unittest.TestCase):
    def test_outside_targets_and_scale(self):
        scores = torch.tensor([[2.0, 3.0], [4.0, 1.0]])
        self.assertEqual(realized(scores, torch.tensor([-1, 1])).tolist(), [0.0, 1.0])

    @torch.no_grad()
    def test_decisions_match_direct_logits_and_keep_labels_out(self):
        torch.manual_seed(58)
        base = Decoder(replace(small_config(), layers=11)).eval()
        head = CandidateHead("combined")
        head.edit[-1].weight.normal_()
        review = ValueReview(head)
        rows = torch.randint(0, 32, (22, 16))
        train = collect(base, rows[:16])
        data = collect(base, rows[16:])
        scale = fit(review, train)
        self.assertGreaterEqual(scale, 0.5)
        self.assertLessEqual(scale, 2)
        self.assertEqual(fit_scale(train._replace(target=torch.full_like(train.target, -1))), 1)
        report = evaluate(review, data, scale, 15)["results"]
        other = evaluate(review, data._replace(target=data.target.roll(1)), scale, 15)["results"]
        model = ValueDecoder(base, review)
        for effort in ("low", "medium", "high", "xhigh"):
            logits, used = model(rows[16:, :-1], effort=effort, inspect=True)
            loss = F.cross_entropy(logits.flatten(0, 1), rows[16:, 1:].flatten())
            self.assertAlmostEqual(report[effort]["nll"], loss.item(), places=5)
            self.assertEqual(report[effort]["mean_passes"], used.double().mean().item())
            for key in ("applied", "changed", "passes"):
                self.assertEqual(report[effort][key], other[effort][key])
            self.assertAlmostEqual(
                report[effort]["vs_always"]["delta"], report[effort]["nll"] - report["always"]["nll"]
            )
