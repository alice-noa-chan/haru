import unittest
from dataclasses import replace

from checks.story_writer import assess
from checks.writing_data import check_split, practice, scenes
from haru.v4_data import fit


class WritingDataTests(unittest.TestCase):
    def test_identical_or_truncated_plans_cannot_count_as_two_endings(self):
        scene = next(scenes("combination"))
        a, b = [dict(text=text, stopped=True) for text in scene.answers()]
        output = dict(actor=scene.actor, endings=[a, b], pick=0)
        self.assertTrue(assess(scene, output)["both"])
        for second in (a, dict(b, stopped=False)):
            output["endings"][1] = second
            self.assertEqual(assess(scene, output)["valid_attempts"], 1)
        failed = assess(scene, dict(actor=None, endings=[], pick=None))
        self.assertFalse(any(failed.values()))

    def test_all_four_held_combinations_are_absent_even_from_negative_examples(self):
        tok = fit(["abc"], 258)
        train = practice()
        held = list(scenes("combination"))
        self.assertEqual((len(train), len(held)), (48, 8))
        check_split(tok, train, held)
        check_split(tok, train, list(scenes("paraphrase")))
        with self.assertRaisesRegex(ValueError, "prompt"):
            check_split(tok, train, list(scenes("practice")))
        bad = replace(train[0], alternatives=(("누구", held[0].answers()[0].removeprefix(held[0].actor)),))
        with self.assertRaisesRegex(ValueError, "ending"):
            check_split(tok, [bad], held)

    def test_pair_reverses_only_the_event_and_the_actor(self):
        for split in ("practice", "familiar", "combination", "paraphrase"):
            rows = list(scenes(split))
            for first, second in zip(rows[::2], rows[1::2], strict=True):
                self.assertEqual(first.request.story.replace("건네지 않았어요", "건넸어요"), second.request.story)
                self.assertEqual(first.actor, second.other)
                self.assertEqual(first.request.goal, second.request.goal)
                self.assertEqual(len(set(first.answers())), 2)
