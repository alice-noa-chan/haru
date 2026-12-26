import unittest
from unittest.mock import patch

import torch

from haru.architecture import Decoder
from haru.pilot_transfer import evaluate, likelihood, original_pilot
from tests.test_reasoning import small_config


class PilotTransferTests(unittest.TestCase):
    @patch("haru.pilot_transfer.load_base")
    @patch("haru.pilot_transfer.digest", return_value="abc")
    def test_original_tokenizer(self, _, load):
        with self.assertRaisesRegex(ValueError, "question tokenizer"):
            original_pilot("model", "tokenizer", "bad")
        load.assert_not_called()
        load.return_value = ("model", {}, {})
        self.assertEqual(original_pilot("model", "tokenizer", "abc"), "model")

    def test_batch_matches_sequential_scoring(self):
        model = Decoder(small_config())
        rows = [([1, 4, 9, 6, 2], 2, 0, 0, 7), ([1, 4, 3], 2, 0, 1, 1)]
        values = likelihood(model, rows)
        for v, (ids, start, _, _, scale) in zip(values, rows, strict=True):
            ref = sum(
                float(model(torch.tensor([ids[:i]])).detach()[0, -1].log_softmax(0)[ids[i]])
                for i in range(start, len(ids))
            )
            self.assertAlmostEqual(v.item(), ref / scale, places=5)
        self.assertEqual(evaluate(model, dict(rows=rows, gold=[0]))["items"], 1)
        with self.assertRaises(ValueError):
            likelihood(model, [([1, 2], 0, 0, 0, 1)])

    def test_ties_and_duplicate_options(self):
        rows = [([1, 2], 1, i, j, 1) for i in range(2) for j in (1, 0)]
        with patch("haru.pilot_transfer.likelihood", return_value=torch.tensor([1.0, 1.0, 3.0, 1.0])):
            result = evaluate(None, dict(rows=rows, gold=[0, 1]), True)
            self.assertEqual(result["predictions"], [-1, 1])
            self.assertEqual(result["strict"], 0)
            with self.assertRaises(ValueError):
                evaluate(None, dict(rows=rows[:2] * 2, gold=[0, 1]))
