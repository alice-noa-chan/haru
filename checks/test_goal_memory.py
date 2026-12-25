import unittest

from haru.goal_memory import GoalMemory


class GoalMemoryTests(unittest.TestCase):
    def test_shared_polite_endings_do_not_outweigh_a_topic(self):
        memory = GoalMemory(["바다가 푸르렀어요.", "계단이 불편했어요."])
        self.assertEqual(memory.match("바다를 구경했어요."), "바다가 푸르렀어요.")

    def test_particles_do_not_hide_a_shared_word(self):
        memory = GoalMemory(["연못에 갔어요.", "운동장에 갔어요.", "연못에 갔어요."])
        self.assertEqual(memory.match("연못으로 가요."), "연못에 갔어요.")
        self.assertEqual(memory.match("운동장을 보세요."), "운동장에 갔어요.")
        self.assertEqual(len(memory.goals), 2)

    def test_no_overlap_ties_and_common_phrases_fall_back(self):
        memory = GoalMemory(["나무 옆에 있어요.", "구름 옆에 있어요."])
        self.assertIsNone(memory.match("나무 구름"))
        self.assertIsNone(memory.match("기차 옆에 있어요."))
        self.assertIsNone(memory.match("완전히 새로운 질문"))
        self.assertIsNone(GoalMemory([]).match("나무"))
