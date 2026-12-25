import unittest

from checks.purpose_cases import held_out, measure


class PurposeTests(unittest.TestCase):
    def test_direction_is_the_only_difference_within_a_pair(self):
        prompts = set()
        for _, (a, b) in held_out():
            self.assertEqual((a.request.story, a.actor, a.material), (b.request.story, b.actor, b.material))
            self.assertEqual(a.answers(reverse=True), b.answers())
            self.assertTrue(set(a.answers()).isdisjoint(b.answers()))
            prompts.update((a.request.prompt, b.request.prompt))
        self.assertEqual(len(prompts), 32)

    def test_fixed_answers_and_unfinished_actions_fail(self):
        _, pair = next(held_out())
        outputs = [
            dict(actor=case.actor, endings=[dict(text=text, stopped=True) for text in case.answers()], pick=0)
            for case in pair
        ]
        self.assertTrue(measure(pair, outputs)["both"])
        unchanged = measure(pair, [outputs[0]] * 2)
        self.assertFalse(unchanged["picked_pair"])
        self.assertEqual(unchanged["opposite"], 2)
        outputs[1]["endings"][0]["stopped"] = False
        outputs[1]["pick"] = None
        self.assertFalse(measure(pair, outputs)["both"])
        with self.assertRaises(ValueError):
            measure(pair, outputs[:1])
