import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.recurrence import SOURCES, ContextReview
from haru.context_fit import fit
from tests.test_reasoning import small_config


class FitTests(unittest.TestCase):
    def test_only_heads_learn(self):
        torch.manual_seed(4)
        base = Decoder(small_config()).eval()
        rows = torch.randint(0, 32, (8, 14))
        original = base(rows).detach().clone()
        heads, history = fit(base, rows)
        self.assertEqual(tuple(heads), SOURCES)
        self.assertTrue(all(param.grad is None for param in base.parameters()))
        self.assertTrue(torch.equal(original, base(rows)))
        for key, head in heads.items():
            torch.manual_seed(647)
            initial = ContextReview(key)
            self.assertFalse(torch.equal(initial.score[0].weight, head.score[0].weight))
            self.assertTrue(torch.isfinite(torch.tensor(history[key][1])))
            self.assertEqual(sum(p.numel() for p in head.parameters()), 289)
