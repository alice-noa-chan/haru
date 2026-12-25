import unittest
from dataclasses import replace

from checks.writing_data import check_split, practice, scenes
from haru.v4_data import fit


class WritingDataTests(unittest.TestCase):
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
