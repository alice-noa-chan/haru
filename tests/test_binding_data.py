import unittest

from haru.binding_data import SPLITS, questions


class BindingDataTests(unittest.TestCase):
    def test_balanced_groups_and_separation(self):
        practice = list(questions("practice", 64))
        seen = {row.answer for row in practice}
        for split in SPLITS:
            rows = list(questions(split, 96))
            self.assertEqual(len({row.prompt for row in rows}), 384)
            self.assertEqual(rows, list(questions(split, 96)))
            if split != "practice":
                self.assertFalse(seen.intersection(row.answer for row in rows))
            for i in range(0, len(rows), 4):
                a, b, c, d = rows[i : i + 4]
                self.assertEqual(a.answer, b.alternative)
                self.assertEqual((a.answer, b.answer), (d.answer, c.answer))
                self.assertEqual(len({row.prompt for row in (a, b, c, d)}), 4)
                for row in (a, b, c, d):
                    self.assertIn("the " + row.answer, row.prompt)
                    self.assertIn("the " + row.alternative, row.prompt)
        with self.assertRaises(ValueError):
            list(questions("unknown", 1))
