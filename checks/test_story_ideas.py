import unittest
from unittest.mock import patch

import torch

from checks.story_ideas import EXAMPLES, GOALS, NAMES, handoff, prompts
from haru.architecture import Config, Decoder
from haru.story_ideas import compare, nucleus, propose
from haru.v4_data import fit


class Ideas(unittest.TestCase):
    def test_prompt_pairs_only_change_the_goal_and_keep_the_predicted_owner(self):
        texts = set()
        for giver, recipient in (NAMES, NAMES[::-1]):
            for example in EXAMPLES.values():
                # A deliberately wrong prediction must stay visible in the prompt.
                pair = prompts(handoff(giver, recipient), giver, example)
                self.assertEqual(pair[0].replace(GOALS[0], GOALS[1]), pair[1])
                self.assertTrue(pair[0].endswith(f"{giver}는 상자를"))
                texts.update(pair)
        self.assertEqual(len(texts), 12)

    def setUp(self):
        torch.manual_seed(7)
        self.model = Decoder(Config(vocab=258, width=16, ffn=32, heads=2, kv_heads=1, layers=4, context=32)).eval()
        self.tok = fit(["abc"], 258)

    def test_private_seed_and_budget(self):
        state = torch.get_rng_state()
        args = dict(attempts=3, steps=6, seed=15)
        a = propose(self.model, [2, 3], 0, 1, **args)
        self.assertEqual(a, propose(self.model, [2, 3], 0, 1, **args))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(all(0 not in row and 1 not in row and len(row) <= 6 for row in a))
        with self.assertRaises(ValueError):
            propose(self.model, [2] * 28, 0, 1, **args)

    def test_nucleus_keeps_crossing_token_and_rejects_invalid_settings(self):
        probs = torch.tensor([[0.4, 0.5, 0.1]]).repeat(100, 1)
        rng = torch.Generator().manual_seed(4)
        self.assertEqual(set(nucleus(probs.log(), 1, 0.7, rng).tolist()), {0, 1})
        for temp, top_p in [(0, 1), (float("nan"), 1), (1, 0), (1, 1.1)]:
            with self.assertRaises(ValueError):
                nucleus(probs, temp, top_p, rng)

    def test_independent_stops_and_empty_attempts(self):
        with patch("haru.story_ideas.nucleus", side_effect=[torch.tensor([1, 5]), torch.tensor([6, 1])]):
            self.assertEqual(propose(self.model, [4], 0, 1, attempts=2, steps=3, seed=1), [[], [5]])
        report = compare(self.model, self.tok, ["a", "b"], [[], []])
        self.assertEqual(report["eligible"], 0)
        self.assertIsNone(report["picks"]["goal_margin"])

    def test_prefix_runs_once_even_with_multiple_continuations(self):
        calls = []
        hook = self.model.embedding.register_forward_pre_hook(lambda m, args: calls.append(tuple(args[0].shape)))
        self.addCleanup(hook.remove)
        with patch("haru.story_ideas.nucleus", side_effect=[torch.tensor([2, 3, 4]), torch.tensor([1, 1, 1])]):
            result = propose(self.model, [5, 6, 7, 8], 0, 1, attempts=3, steps=2, seed=7)
        self.assertEqual(result, [[2], [3], [4]])
        self.assertEqual(calls, [(1, 4), (3, 1)])

    def test_same_ending_reverses_margin_when_goals_swap(self):
        rows = [[], self.tok.encode(" apples").ids]
        a = compare(self.model, self.tok, ["a", "b"], rows)
        b = compare(self.model, self.tok, ["b", "a"], rows)
        self.assertEqual(a["picks"]["mean_logp"], 1)
        self.assertAlmostEqual(a["attempts"][1]["goal_margin"], -b["attempts"][1]["goal_margin"])
        with self.assertRaisesRegex(ValueError, "without cropping"):
            compare(self.model, self.tok, ["a" * 32, "b"], rows)
