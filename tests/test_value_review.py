import unittest
from dataclasses import replace

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateDecoder, CandidateHead, extract
from haru.architecture.value import ValueDecoder, ValueReview, advance, refresh
from tests.test_reasoning import small_config


class ValueReviewTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(58)
        self.base = Decoder(replace(small_config(), layers=11)).eval()
        self.head = CandidateHead("combined")
        self.head.edit[-1].weight.data.normal_()
        self.review = ValueReview(self.head)
        self.model = ValueDecoder(self.base, self.review).eval()
        self.ids = torch.randint(0, 32, (2, 8))

    @torch.no_grad()
    def test_one_pass_matches_original_edit_and_none_bypasses(self):
        self.review.rules["1"].weights.bias[0] = 1
        expected = CandidateDecoder(self.base, self.head)(self.ids, guard=False)
        torch.testing.assert_close(self.model(self.ids, effort="low"), expected)
        torch.testing.assert_close(self.model(self.ids), self.base(self.ids), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            ValueDecoder(self.base, self.review, parameter_limit=20)

    @torch.no_grad()
    def test_only_active_positions_are_revisited_and_best_earlier_edit_survives(self):
        _, _, v, f = extract(self.base, self.ids, (slice(None), -1))
        first = self.review.rules["1"].weights
        first.bias[0] = 1
        first.weight[1, 0] = 2
        v[:, 0] = torch.log(torch.tensor([0.4, 0.7]))
        sizes = []
        handle = self.head.edit.register_forward_hook(lambda m, args, out: sizes.append(len(out)))
        result, used = self.review(v, f, 8)
        handle.remove()
        self.assertEqual(sizes, [2, 1])
        self.assertEqual(used.tolist(), [1, 2])
        torch.testing.assert_close(result, advance(self.head, v, f, torch.zeros_like(v), 0, 1))

    @torch.no_grad()
    def test_repeated_edits_are_causal_and_preserve_mass(self):
        for n, rule in self.review.rules.items():
            rule.weights.bias.copy_(torch.tensor([int(n), int(n) * 2]))
        for effort, limit in (("medium", 2), ("high", 4), ("xhigh", 8)):
            out, used = self.model(self.ids, effort=effort, inspect=True)
            self.assertTrue((used == limit).all())
            sparse = self.model(self.ids[:, :5], positions=(slice(None), -1), effort=effort)
            torch.testing.assert_close(out[:, 4], sparse)
            torch.testing.assert_close(out.logsumexp(-1), self.base(self.ids).logsumexp(-1))
        logits, ids, values, fields = extract(self.base, self.ids, (slice(None), -1))
        change, _ = self.review(values, fields, 8)
        updated = refresh(values, fields, change)
        corrected = logits.scatter_add(1, ids, change).log_softmax(-1)
        torch.testing.assert_close(updated[:, 0, 4] * 8, -(corrected.exp() * corrected).sum(1))
