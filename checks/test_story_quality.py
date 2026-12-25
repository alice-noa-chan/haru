import unittest

import torch

from checks.story_quality import cases, evaluate, summarize
from haru.architecture import Config, Decoder
from haru.v4_data import fit


class StoryQuality(unittest.TestCase):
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
        with self.assertRaisesRegex(ValueError, "cropping"):
            evaluate(Decoder(Config(vocab=258, width=16, ffn=24, heads=2, kv_heads=1, layers=4, context=8)), tok, 8)
