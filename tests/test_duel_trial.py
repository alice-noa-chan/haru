import unittest
from dataclasses import replace

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateHead
from haru.architecture.duel import SOURCES, DuelDecoder
from haru.candidate_trial import collect
from haru.duel_trial import evaluate, fit
from tests.test_reasoning import small_config


class DuelTrialTests(unittest.TestCase):
    def test_fitting_ignores_unreachable_labels(self):
        torch.manual_seed(73)
        base = Decoder(replace(small_config(), layers=11, vocab=64)).eval()
        data = collect(base, torch.randint(0, 64, (9, 21)), count=32)
        pair = data.take((data.target == 0) | (data.target == 1))
        a, b = (fit(x, "combined", epochs=1) for x in (data, pair))
        for left, right in zip(a.parameters(), b.parameters(), strict=True):
            torch.testing.assert_close(left, right)
        with self.assertRaises(ValueError):
            fit(data._replace(target=torch.full_like(data.target, -1)), "combined")

    @torch.no_grad()
    def test_trial_matches_full_logits_for_both_paths(self):
        torch.manual_seed(35)
        base = Decoder(replace(small_config(), layers=11, vocab=64)).eval()
        wide = CandidateHead("combined")
        wide.edit[-1].weight.normal_()
        rows = torch.randint(0, 64, (4, 21))
        data = collect(base, rows, count=32)
        with torch.enable_grad():
            heads = {k: fit(data, k, epochs=1) for k in SOURCES}
        r = evaluate(heads, wide, data, 20)
        for name, extra in (("combined", None), ("merged", wide)):
            model = DuelDecoder(base, heads["combined"], extra)
            logits = model(rows[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten())
            self.assertAlmostEqual(r["results"][name]["nll"], loss.item(), places=5)
            self.assertEqual(r["results"][name]["correct"], int((logits.argmax(-1) == rows[:, 1:]).sum()))
