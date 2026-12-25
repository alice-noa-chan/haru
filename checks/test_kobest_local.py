import unittest

from checks.kobest_local import TESTS, summary


class KoBestTests(unittest.TestCase):
    def test_only_accept_all_examples_and_average_tasks_equally(self):
        scores = {f"kobest_{k}": dict(n=n, accuracy=float(k == "wic")) for k, (n, _) in TESTS.items()}
        result = summary(scores)
        self.assertEqual(result["examples"], 4561)
        self.assertAlmostEqual(result["macro_accuracy"], 0.2)
        self.assertAlmostEqual(result["chance"], 0.45)
        scores["kobest_boolq"]["n"] -= 1
        with self.assertRaises(ValueError):
            summary(scores)
        del scores["kobest_boolq"]
        with self.assertRaises(ValueError):
            summary(scores)
