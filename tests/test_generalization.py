import unittest

import numpy as np

from haru.generalization import compare, host_rows, sample_rows, training_rows


class GeneralizationTests(unittest.TestCase):
    def test_replay_separates_seen_late_and_additional_rows(self):
        identity = dict(seed=7, batch=4, updates=80)
        order = np.random.default_rng(7).permutation(400)
        rows = training_rows(identity, 400, 40, order[320:340].reshape(-1, 2))
        self.assertTrue(set(rows["previous"]) <= set(order[:160]))
        self.assertTrue(set(rows["late"]) <= set(order[160:320]))
        np.testing.assert_array_equal(rows["continuation"], order[320:340])
        with self.assertRaises(ValueError):
            training_rows(identity, 400, 40, order[319:339])

    def test_host_windows_exclude_previous_evaluation(self):
        meta = dict(first_valid_rows=list(range(0, 400, 2)), valid=dict(hosts=200, windows=400))
        rows = host_rows(meta, np.arange(128))
        self.assertEqual(len(set(rows)), 128)
        self.assertTrue(all(i >= 128 and i % 2 == 0 for i in rows))
        with self.assertRaises(ValueError):
            host_rows(meta, np.arange(200))
        with self.assertRaises(ValueError):
            sample_rows([1, 1, 2], 2)

    def test_pairing_uses_the_final_model_as_reference(self):
        r = compare(np.array([2.0, 3.0, 4.0]), np.array([3.0, 3.0, 3.0]))
        self.assertEqual(r["better"], 1)
        self.assertAlmostEqual(r["paired_se"], 1 / np.sqrt(3))
        self.assertEqual(r["delta"], 0.0)
        with self.assertRaises(ValueError):
            compare(np.array([np.nan, 1.0]), np.ones(2))
