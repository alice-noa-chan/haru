import unittest
from collections import Counter

from checks.focus_trial import LastSentence, examples
from checks.goal_order import pairs
from checks.purpose_practice import goal_pairs
from checks.story_overlap import evaluation_prompts
from haru.goal_focus import GoalFocus, sentences
from haru.goal_memory import PairedGoals


class OrderTests(unittest.TestCase):
    def test_fit_never_sees_evaluation_sentences_or_action_words(self):
        training = {s for pair in examples() for text in pair for s in sentences(text)}
        study = {s for _, pair in pairs() for case in pair for s in sentences(case.request.goal)}
        self.assertTrue(training.isdisjoint(study))
        for current, past in examples():
            self.assertEqual(current.split()[1:], past.split()[1:])
        learned = GoalFocus.fit(examples())
        self.assertTrue(all(value != 0 for value in learned.weights.values()))
        self.assertEqual(LastSentence.select("첫째. 둘째."), "둘째")

    def test_equal_words_opposite_goals_and_balanced_order(self):
        prompts = set()
        starts = Counter()
        for split, (a, b) in pairs():
            self.assertEqual(Counter(a.request.prompt.split()), Counter(b.request.prompt.split()))
            self.assertNotEqual(a.request.goal, b.request.goal)
            self.assertEqual(a.answers(reverse=True), b.answers())
            starts[split, a.request.goal.startswith(("지금", "결국"))] += 1
            prompts.update([a.request.prompt, b.request.prompt])
        self.assertEqual(len(prompts), 48)
        self.assertTrue(prompts <= set(evaluation_prompts()))
        self.assertEqual(list(starts.values()), [4] * 6)

    def test_bag_of_terms_does_not_see_the_reversal(self):
        old = PairedGoals(goal_pairs(), task_prefixes=True)
        for _, (a, b) in pairs():
            self.assertEqual(old.match(a.request.goal), old.match(b.request.goal))
