import unittest

from checks.purpose_practice import goal_pairs, practice
from haru.goal_memory import PairedGoals


class PairedGoalTests(unittest.TestCase):
    def test_fit_uses_only_practice_goals_and_keeps_both_directions(self):
        families = goal_pairs()
        memory = PairedGoals(families)
        self.assertEqual(
            {g for group in families for pair in group for g in pair}, {r.request.goal for r in practice()}
        )
        for group in families:
            for pair in group:
                for side, goal in enumerate(pair):
                    self.assertEqual(memory.match(goal), group[0][side])

    def test_transfer_a_short_direction_word_between_tasks(self):
        memory = PairedGoals([[("창문 열기", "창문 안 열기")], [("상자 풀기", "상자 못 풀기")]])
        self.assertEqual(memory.match("상자 안 풀기"), "상자 못 풀기")
        self.assertIsNone(memory.match("상자"))
        self.assertIsNone(memory.match("안"))
        self.assertIsNone(memory.match("고래"))

    def test_verb_suffix_alone_cannot_choose_a_task_in_prefix_mode(self):
        goals = PairedGoals(goal_pairs(), task_prefixes=True)
        self.assertIsNone(goals.match("계단을 내려오지 못했어요."))
        self.assertIsNone(goals.match("답장이 오지 않았어요."))
        for group in goals.families:
            for pair in group:
                for side, goal in enumerate(pair):
                    self.assertEqual(goals.match(goal), group[0][side])

    def test_reject_unbalanced_or_contradictory_labels(self):
        for data in ([], [[]], [[("가", "나")], []], [[("가", "나")], [("다", "가")]]):
            with self.assertRaises(ValueError):
                PairedGoals(data)
