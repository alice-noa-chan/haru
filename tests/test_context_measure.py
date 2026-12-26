import tempfile
import unittest
from pathlib import Path

import torch

from haru.architecture import Decoder
from haru.architecture.recurrence import ContextReview, observe
from haru.context_measure import measure, recent
from haru.reasoning_io import load_head
from tests.test_reasoning import small_config


class MeasurementTests(unittest.TestCase):
    def test_fixed_prompt_scores_only_the_continuation(self):
        torch.manual_seed(72)
        base = Decoder(small_config()).eval()
        rows = torch.tensor([[1, 2, 3, 4, 5, 4], [6, 7, 8, 9, 8, 9]])
        head = ContextReview("both")
        result = measure(base, {"full": head, "prompt": head}, rows, prompt=3)
        expected = []
        for pos in range(3, 6):
            seen, _ = observe(base, rows[:, :pos], (slice(None), -1))
            expected.extend(-head(seen.before(3)).detach()[torch.arange(2), rows[:, pos]].log())
        self.assertAlmostEqual(result["prompt"]["nll"], torch.stack(expected).double().mean().item(), places=5)
        with self.assertRaises(ValueError):
            measure(base, {}, rows, prompt=6)

    def test_cached_limits_match_independent_calls(self):
        base = Decoder(small_config()).eval()
        ids = torch.randint(0, 32, (2, 26))
        full, _ = observe(base, ids)
        for limit in (1, 16, None):
            direct, _ = observe(base, ids, limit=limit)
            cached = recent(full, limit)
            self.assertTrue(torch.equal(direct.visible, cached.visible))
            head = ContextReview("both")
            torch.testing.assert_close(head(direct), head(cached))

    def test_breakdown(self):
        torch.manual_seed(54)
        base = Decoder(small_config()).eval()
        head = ContextReview("both")
        with torch.no_grad():
            head.score[-1].bias.fill_(8)
        rows = torch.tensor([[1, 2, 1, 2, 3], [1, 5, 5, 4, 3], [1, 4, 3, 2, 3]])
        result = measure(base, {"test": head}, rows)
        arm = result["test"]
        self.assertEqual(arm["available"]["count"], 3)
        self.assertEqual(arm["absent"]["count"], 9)
        self.assertEqual(arm["absent"]["fixes"], 0)
        self.assertAlmostEqual(arm["delta"], (arm["available"]["delta"] + 3 * arm["absent"]["delta"]) / 4)
        self.assertEqual(arm["correct"] - result["dense"]["correct"], arm["fixes"] - arm["lost"])

    def test_head_requires_original_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "head.pt"
            torch.save(dict(binding={"id": 5}, source="both", head=ContextReview("both").state_dict()), path)
            self.assertEqual(load_head(path, {"id": 5}).source, "both")
            with self.assertRaises(ValueError):
                load_head(path, {"id": 6})
