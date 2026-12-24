import unittest

from haru.association_data import assignments
from haru.negative_probe import arithmetic, distraction


class NegativeTests(unittest.TestCase):
    def test_copy_is_always_wrong_in_arithmetic(self):
        rows = list(arithmetic())
        self.assertEqual(len({row.prompt for row in rows}), 140)
        for row in rows:
            self.assertNotIn(row.answer, row.prompt.split())
            self.assertIn(row.alternative, row.prompt.split())

    def test_intervention_preserves_target_and_repeats_other_subject(self):
        for plain, changed in zip(assignments("objects", 48, 291), distraction(), strict=True):
            self.assertEqual(plain[1:], changed[1:])
            self.assertNotEqual(plain.prompt, changed.prompt)
            role = changed.prompt.split(". ")[2].split()[1]
            self.assertIn(f"The {role} packed the {changed.alternative}.", changed.prompt)
