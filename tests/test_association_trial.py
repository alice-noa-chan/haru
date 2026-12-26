import unittest

import torch

from haru.architecture import Decoder
from haru.association_data import assignments
from haru.association_trial import evaluate, fit, prepare
from haru.binding_data import questions
from haru.recall_trial import cache
from tests.test_reasoning import small_config


class AssociationTrialTests(unittest.TestCase):
    def test_matched_practice_targets(self):
        a = list(questions("practice", 96))
        b = list(assignments("varied", 96, 379))
        self.assertEqual([q.answer for q in a], [q.answer for q in b])
        self.assertEqual(sum(p.prompt == q.prompt for p, q in zip(a, b, strict=True)), 128)

    def test_frozen_inputs_and_control(self):
        base = Decoder(small_config()).requires_grad_(False)
        rows = [([1, 2, 3, 1], [i, 5 - i]) for i in [2, 3, 3, 2]] * 8
        batch = prepare(torch.rand(32, 5), cache(base, rows))
        original = batch.draft.clone()
        ref = evaluate(None, {"test": batch}, batch, False)
        self.assertEqual(ref["english"]["changed"], 0)
        for repeats, protect in [(False, True), (True, True), (True, False)]:
            head = fit(batch, batch, repeats, protect, epochs=2)
            result = evaluate(head, {"test": batch}, batch, repeats)
            self.assertTrue(0 < result["english"]["nll"] < 100)
        self.assertTrue(torch.equal(batch.draft, original))
