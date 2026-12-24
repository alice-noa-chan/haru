import unittest

import torch

from haru.architecture.intervention import STATS
from haru.gate_cache import Examples
from haru.gate_confirm import ceilings, fit_weak, summarize


class ConfirmTests(unittest.TestCase):
    def test_ceiling_excludes_errors_with_no_good_proposal(self):
        top = torch.tensor(
            [[False, True, False, False], [False] * 4, [True, True, False, False], [False, False, False, True]]
        )
        data = Examples(torch.randn(4, STATS + 8), 1.0 - top.float(), top, top, top != top[:, :1])
        result = ceilings(data)
        self.assertEqual(result["draft_errors"], 3)
        self.assertEqual(result["recoverable"], 2)
        self.assertEqual(result["full_edit_harms"], 1)
        self.assertEqual(result["full_edit_fixes"], 1)
        self.assertEqual(result["minimum_nll"], 0.25)
        gate, cutoff = fit_weak(data, data, 100)
        decisions = (gate(data.features).flatten().sigmoid() > cutoff).long()
        self.assertLessEqual(summarize(data, decisions, 2)["delta_nll"], 0.0)
