import unittest

import torch

from checks.story_practice import STEPS, batches, check_splits, stories, train
from haru.architecture import Config, Decoder
from haru.v4_data import fit


class StoryPractice(unittest.TestCase):
    def test_all_splits_have_distinct_prompts(self):
        tok = fit(["abc"], 258)
        practice, transfer = batches(tok), batches(tok, held_out=True)
        self.assertEqual(len(practice), STEPS)
        self.assertEqual(len(transfer), 12)
        self.assertEqual(len({p for pair, _ in stories() for p in pair}), 6 * STEPS)
        check_splits(tok, practice, transfer)
        with self.assertRaisesRegex(ValueError, "separate"):
            check_splits(tok, practice, practice)

    def test_color_questions_alternate_the_person_with_the_correct_object(self):
        for i, (prompts, choices) in enumerate(list(stories())[::3]):
            for prompt, answer in zip(prompts, choices, strict=True):
                sentence = prompt.split(". ")[i % 2]
                self.assertTrue(prompt.split(". ")[-1].startswith(sentence[:-1].split("는 ")[0] + "가"))
                self.assertIn(answer.removesuffix("이에요."), sentence)

    def test_only_attention_projections_change(self):
        tok = fit(["abc"], 258)
        model = Decoder(Config(vocab=258, width=16, heads=2, kv_heads=1, layers=4, ffn=32, context=512))
        before = {k: v.detach().clone() for k, v in model.named_parameters()}
        count = train(model, batches(tok)[:1], 4.0)
        self.assertEqual(count, sum(block.qkv_gate.weight.numel() for block in model.blocks))
        for key, param in model.named_parameters():
            self.assertEqual(not torch.equal(param, before[key]), key.endswith("qkv_gate.weight"), key)
