import json
import unittest

from checks.purpose_practice import goal_pairs
from checks.writing_transfer import open_requests
from haru.goal_focus import GoalFocus
from haru.goal_memory import PairedGoals


class FocusTests(unittest.TestCase):
    def test_sentence_choice_follows_the_marker_in_either_position(self):
        focus = GoalFocus.fit([("오늘은 달려요.", "어제는 달려요.")])
        restored = GoalFocus(json.loads(json.dumps(focus.weights)))
        for text in ("오늘은 쉬어요. 어제는 놀아요!", "어제는 놀아요? 오늘은 쉬어요."):
            self.assertEqual(restored.select(text), "오늘은 쉬어요")
        self.assertIsNone(restored.select("어제는 달려요. 모레는 쉬어요."))
        self.assertIsNone(restored.select("오늘은 쉬어요. 오늘은 놀아요."))
        self.assertIsNone(restored.select("..."))

    def test_single_goals_pass_through_and_a_tie_declines(self):
        focus = GoalFocus({"지금": 1.0})
        original = PairedGoals(goal_pairs())
        scoped = PairedGoals(goal_pairs(), focus=focus)
        for request in open_requests():
            self.assertEqual(scoped.match(request.goal), original.match(request.goal))
        goal = goal_pairs()[0][0][0]
        self.assertIsNone(scoped.match(goal + " " + goal))

    def test_bad_inputs_and_nonfinite_scores_are_rejected(self):
        for weights in [None, {}, {"a": True}, {"a": float("nan")}, {"a": "1"}]:
            with self.assertRaises(ValueError):
                GoalFocus(weights)
        for examples in [[], [("같아", "같아")], [("둘. 셋.", "하나")]]:
            with self.assertRaises(ValueError):
                GoalFocus.fit(examples)
