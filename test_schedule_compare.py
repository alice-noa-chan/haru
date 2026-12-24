import copy
import unittest

from haru.schedule_compare import paired, summarize


class ScheduleCompareTests(unittest.TestCase):
    def records(self):
        control = dict(
            arm="dense",
            settings=dict(rows=2, steps=4, order="a"),
            initial_loss=3.0,
            checkpoints={i: dict(rows=[1.0, 3.0], correct=1, nll=2.0) for i in "124"},
        )
        variant = copy.deepcopy(control)
        variant["arm"] = "cosine"
        variant["checkpoints"]["4"] = dict(rows=[2.0, 1.0], correct=2, nll=1.5)
        return dict(dense=control, cosine=variant)

    def test_paired_summary(self):
        row = summarize(self.records())["results"]["cosine"]["4"]
        self.assertEqual(row["net"], 1)
        self.assertEqual(row["better"], 1)
        self.assertEqual(row["delta_nll"], -0.5)
        self.assertAlmostEqual(row["paired_se"], 1.5)

    def test_reject_mismatches(self):
        for path, key, replacement in (
            (["settings"], "order", "b"),
            ([], "initial_loss", 3.1),
            (["checkpoints", "4"], "rows", [2.0, 2.0]),
            (["checkpoints", "4"], "correct", 513),
        ):
            data = self.records()
            obj = data["cosine"]
            for k in path:
                obj = obj[k]
            obj[key] = replacement
            with self.assertRaises(ValueError):
                summarize(data)
        with self.assertRaises(ValueError):
            paired([1.0, float("inf")], [1.0, 2.0])
