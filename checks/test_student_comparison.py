import unittest

from checks.student_comparison import MATCH, curve


class StudentComparisonTests(unittest.TestCase):
    def test_control_and_final_point(self):
        base = dict.fromkeys(MATCH, 1)
        base.update(initial_nll=9.0, history=[dict(updates=10, nll=3.0)], monitor=dict(final=dict(updates=11, nll=2.5)))
        kd = dict(base, distillation={}, monitor=dict(final=dict(updates=11, nll=2.4)))
        self.assertAlmostEqual(curve(base, kd)[-1]["delta"], -0.1)
        with self.assertRaisesRegex(ValueError, "order_sha256"):
            curve(base, dict(kd, order_sha256="different"))
        with self.assertRaisesRegex(ValueError, "validation checkpoints"):
            curve(base, dict(kd, history=[dict(updates=9, nll=1.0)]))
        with self.assertRaisesRegex(ValueError, "Initial"):
            curve(base, dict(kd, initial_nll=8.9))
