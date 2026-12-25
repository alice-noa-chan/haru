import unittest

import torch

from checks.story_quality import cases, evaluate, question_only, score_cases, summarize
from checks.story_response import response
from haru.architecture import Config, Decoder
from haru.v4_data import fit


class StoryQuality(unittest.TestCase):
    def test_small_shift_can_favor_the_right_answer_without_changing_the_winner(self):
        scores = torch.tensor([[[5, 1], [3, 1]], [[2, 3], [4, 3]], [[0, 0], [0, 0]]])
        questions = torch.tensor([[[4, 1]], [[0, 0]], [[0, 0]]])
        report = response(scores, questions)
        self.assertEqual(report["raw"]["strict"], 0)
        self.assertEqual(report["minus_question"]["strict"], 1)
        self.assertEqual([report[k] for k in ("toward", "away", "flat")], [1, 1, 1])
        self.assertEqual(report["mean_shift"], 0)
        self.assertEqual(report["mean_abs_midpoint"], 1)
        self.assertAlmostEqual(report["mean_abs_shift"], 2 / 3)
        with self.assertRaises(ValueError):
            response(scores, scores)
        with self.assertRaises(ValueError):
            response(scores, questions.float().fill_(torch.nan))

    def test_question_control_removes_the_whole_story_including_the_delay(self):
        questions = {}
        for gap, style, task, prompts, choices in cases():
            first, second = map(question_only, prompts)
            self.assertEqual(first, second)
            self.assertNotIn(".", first)
            key = (style, task, tuple(choices))
            if gap == "near":
                questions[key] = first
            else:
                self.assertEqual(first, questions[key])
        with self.assertRaises(ValueError):
            question_only("Missing the sentence boundary")

    def test_constant_winner_and_ties_cannot_pass(self):
        scores = torch.tensor([[[3, 2], [2, 3]], [[3, 2], [3, 2]], [[1, 1], [1, 2]]])
        self.assertEqual(summarize(scores), dict(pairs=3, correct=4, strict=1, unchanged=1, ties=1))
        with self.assertRaises(ValueError):
            summarize(torch.full((1, 2, 2), float("nan")))

    def test_all_prompts_are_distinct_and_both_alternatives_differ(self):
        prompts = set()
        for _, _, _, pair, choices in cases():
            self.assertEqual(len(set(choices)), 2)
            prompts.update(pair)
        self.assertEqual(len(prompts), 96)

    def test_real_model_scores_the_whole_prompt_or_rejects_it(self):
        torch.manual_seed(33)
        tok = fit(["abc"], 258)
        config = Config(vocab=258, width=16, ffn=24, heads=2, kv_heads=1, layers=4, context=512)
        model = Decoder(config).eval()
        result = evaluate(model, tok, 8)
        self.assertEqual(result["all"]["pairs"], 48)
        self.assertEqual(result["delayed"]["pairs"], 24)
        self.assertEqual(result["holder"]["pairs"], 16)
        controls, groups = score_cases(model, tok, 8, questions_only=True)
        self.assertEqual(controls.shape, (48, 1, 2))
        self.assertEqual(len(groups["all"]), 48)
        with self.assertRaisesRegex(ValueError, "cropping"):
            evaluate(Decoder(Config(vocab=258, width=16, ffn=24, heads=2, kv_heads=1, layers=4, context=8)), tok, 8)
