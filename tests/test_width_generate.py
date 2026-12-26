import unittest
from dataclasses import replace

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateHead
from haru.architecture.duel import Duel
from haru.width_generate import MODES, compare, select
from tests.test_reasoning import small_config


class WidthGenerationTests(unittest.TestCase):
    def test_identity_and_width_selection(self):
        torch.manual_seed(19)
        base = Decoder(replace(small_config(), layers=11, vocab=64)).eval()
        heads = {f"combined_{k}": CandidateHead("combined") for k in (16, 32)}
        duel = Duel("combined")
        for count in (16, 32):
            model, options = select(base, heads, duel, f"combined_{count}")
            self.assertEqual(model.count, count)
            self.assertFalse(options["guard"])
        with self.assertRaises(ValueError):
            select(base, heads, None, "merged")
        results = compare(base, heads, duel, torch.tensor([[3, 5, 7], [8, 7, 4]]), 0, 1)
        self.assertEqual(set(results), set(MODES))
        for row in results.values():
            self.assertEqual(row, results["dense"])
