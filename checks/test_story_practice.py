import hashlib
import unittest

import numpy as np
import torch

from checks.story_practice import STEPS, batches, check_splits, replay_rows, stories, story_loss, train
from haru.architecture import Config, Decoder
from haru.v4_data import fit


class StoryPractice(unittest.TestCase):
    def test_replay_uses_the_original_shuffled_rows(self):
        rows = np.arange(80).reshape(40, 2)
        order = np.random.default_rng(7).permutation(40)[:32]
        identity = dict(batch=4, updates=8, seed=7, order=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest())
        torch.testing.assert_close(replay_rows(rows, identity), torch.tensor(rows[order[:STEPS]], dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "original pilot"):
            replay_rows(rows, dict(identity, seed=8))

    def test_replay_skips_padding_and_keeps_the_last_prediction(self):
        model = Decoder(Config(vocab=258, width=16, heads=2, kv_heads=1, layers=4, ffn=32, context=512))
        row = torch.tensor([2, 5, 1, 0, 0])
        expected = torch.nn.functional.cross_entropy(model(row[None, :2])[0], row[1:3])
        torch.testing.assert_close(story_loss(model, row), expected)
        with self.assertRaisesRegex(ValueError, "real target"):
            story_loss(model, torch.zeros_like(row))
        practice = batches(fit(["abc"], 258))[:1]
        with self.assertRaisesRegex(ValueError, "one ordinary"):
            train(model, practice, 4.0, replay=[])
        train(model, practice, 4.0, replay=[row])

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
