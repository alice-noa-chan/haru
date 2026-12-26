import unittest

from haru.count_data import prompts


class CountDataTests(unittest.TestCase):
    def test_same_quantities_with_different_training_language(self):
        original = list(prompts("fit"))
        varied = list(prompts("varied"))
        self.assertEqual([r[1:] for r in original], [r[1:] for r in varied])
        self.assertEqual(len(set(varied)), 1792)
        self.assertFalse(set(original) & set(varied))
        for text, _, _ in varied:
            self.assertNotIn("marble", text)
            self.assertNotIn("received", text)
        self.assertEqual(len(list(prompts("transfer"))), 112)

    def test_paired_changes_and_disjoint_prompts(self):
        seen = set()
        for key, size in (
            ("fit", 1792),
            ("familiar", 112),
            ("verbs", 112),
            ("noise", 112),
            ("digits", 112),
            ("two", 80),
        ):
            records = list(prompts(key))
            self.assertEqual(len(records), size)
            for a, b in zip(records[::2], records[1::2], strict=True):
                self.assertEqual(a[1], b[1])
                self.assertEqual(a[2], -b[2])
                self.assertNotEqual(a[0], b[0])
                for text, n, delta in (a, b):
                    self.assertTrue(1 <= n + delta <= 9)
                    self.assertNotIn(text, seen)
                    seen.add(text)
