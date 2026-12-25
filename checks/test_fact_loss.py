import unittest

import torch

from haru.answer_scores import score_answers
from haru.architecture import Config, Decoder
from haru.fact_loss import encode_fact, fact_losses, fact_scores
from haru.v4_data import fit


class FactLoss(unittest.TestCase):
    def test_ranking_gradient_rewards_both_correct_answers(self):
        scores = torch.tensor([[[-1.0, -2.0], [-3.0, -4.0]]], requires_grad=True)
        nll, rank = fact_losses(scores)
        self.assertEqual(nll.item(), 2.5)
        rank.backward()
        torch.testing.assert_close(scores.grad.sign(), torch.tensor([[[-1.0, 1.0], [1.0, -1.0]]]))
        self.assertGreater(scores.grad[0, 1, 0], scores.grad[0, 0, 1])

    def test_training_matches_inference_for_unequal_answers_and_padding(self):
        tok = fit(["abc"], 258)
        pair = encode_fact(tok, ["A", "Longer"], ["one", "two words"])
        model = Decoder(Config(vocab=258, width=16, heads=2, kv_heads=1, layers=4, ffn=32, context=32))
        scores = fact_scores(model, [pair])
        expected = [s / len(row[1]) for (s, _), row in zip(score_answers(model, pair, 1), pair, strict=True)]
        torch.testing.assert_close(scores.flatten(), torch.tensor(expected))
        sum(fact_losses(scores)).backward()
        grad = model.blocks[0].qkv_gate.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.norm().item(), 0)
        with self.assertRaisesRegex(ValueError, "whole fact"):
            fact_scores(model, [encode_fact(tok, ["a" * 50, "b"], ["c", "d"])])
        with self.assertRaises(ValueError):
            fact_scores(model, [pair[:-1]])

    def test_reject_missing_and_duplicate_facts(self):
        tok = fit(["abc"], 258)
        for prompts, answers in [(["a"], ["c", "d"]), (["a", "a"], ["c", "d"]), (["a", "b"], ["c", "c"])]:
            with self.assertRaises(ValueError):
                encode_fact(tok, prompts, answers)
