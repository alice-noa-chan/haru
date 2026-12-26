import unittest

from haru.link_rescore import apply_changes


class RescoreTests(unittest.TestCase):
    def test_preserve_untouched_scores(self):
        old = [(-1.0, False), (-2.0, False), (-3.0, True)]
        cpu = [(-1.00001, False), (-3.0, True)]
        new, count, error = apply_changes(old, [0, 2], cpu, [cpu[0], (-2.5, True)])
        self.assertEqual(count, 1)
        self.assertAlmostEqual(error, 0.00001)
        self.assertEqual(new, [old[0], old[1], (-2.5, True)])
        self.assertEqual(old[2], (-3.0, True))
        with self.assertRaises(ValueError):
            apply_changes(old, [0], [(-3.0, False)], [(-3.0, False)])
