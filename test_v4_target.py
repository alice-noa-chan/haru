import unittest

from haru.v4_target import SAMPLES, gap


class TargetTest(unittest.TestCase):
    def setUp(self):
        self.report = {
            "n_samples": {k: {"effective": n} for k, n in SAMPLES.items()},
            "results": {k: {"acc_norm,none": 0.5 if k == "piqa" else 0.25} for k in SAMPLES},
        }

    def test_no_estimated_am4(self):
        result = gap(self.report, 10)
        self.assertIsNone(result["index"])
        self.assertEqual(result["am4_needed_to_tie"], 62.5)
        self.assertEqual(gap(self.report, 10, 62.5)["index"], 10)

    def test_arc_has_one_vote(self):
        self.report["results"]["arc_easy"]["acc_norm,none"] = 1
        self.assertAlmostEqual(gap(self.report, 10, 25)["index"], 50 / 3.75)

    def test_limits(self):
        with self.assertRaises(ValueError):
            gap(self.report, 10, float("nan"))
        self.report["n_samples"]["piqa"]["effective"] -= 1
        with self.assertRaisesRegex(ValueError, "piqa"):
            gap(self.report, 10)
