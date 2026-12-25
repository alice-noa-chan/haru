import unittest
from dataclasses import replace
from types import SimpleNamespace

from checks.purpose_cases import held_out, measure
from checks.purpose_practice import check_split, practice


class PurposeTests(unittest.TestCase):
    def test_practice_pairs_share_everything_except_the_goal(self):
        rows = practice()
        self.assertEqual(len(rows), 64)
        targets = {(r.request.story, r.actor, r.body, r.plan) for r in rows}
        for row in rows:
            actor, opposite = row.alternatives[1]
            self.assertIn((row.request.story, actor, opposite, row.plan), targets)
        for _, pair in held_out():
            for case in pair:
                self.assertTrue(all(case.material not in r.request.story and case.actor != r.actor for r in rows))

    def test_split_also_excludes_a_judge_foil_without_the_actor(self):
        tokenizer = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=list(text)))
        rows = practice()
        check_split(tokenizer, rows, held_out())
        _, (case, _) = next(held_out())
        foil = ("다래", case.answers()[0].removeprefix(case.actor))
        with self.assertRaisesRegex(ValueError, "ending"):
            check_split(tokenizer, [replace(rows[0], alternatives=(foil,))], held_out())
        with self.assertRaisesRegex(ValueError, "goal"):
            check_split(tokenizer, [replace(rows[0], request=case.request)], held_out())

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
