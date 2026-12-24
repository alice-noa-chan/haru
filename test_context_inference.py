import argparse
import unittest
from unittest.mock import Mock

import torch

from haru.architecture import Decoder
from haru.architecture.recurrence import LOOKBACK, ContextDecoder, ContextReview, observe
from haru.inference import add_review_options, review_options
from test_reasoning import small_config


class DecoderTests(unittest.TestCase):
    @torch.inference_mode()
    def test_fast_generation_matches_full_scoring(self):
        torch.manual_seed(51)
        base = Decoder(small_config()).eval()
        head = ContextReview("both")
        model = ContextDecoder(base, head)
        ids = torch.randint(0, 32, (2, 161))
        self.assertTrue(torch.equal(model(ids), base(ids)))
        for effort, lookback in LOOKBACK.items():
            if effort == "none":
                continue
            full = model(ids, effort=effort)
            out = model(ids, positions=(slice(None), -1), effort=effort)
            torch.testing.assert_close(out, full[:, -1])
            seen, _ = observe(base, ids, (slice(None), -1), limit=lookback)
            self.assertEqual(int(seen.visible[0].sum()), lookback or 160)
            torch.testing.assert_close(full[:, :7], model(ids[:, :7], effort=effort))
        with self.assertRaises(ValueError):
            ContextDecoder(base, head, parameter_limit=1)

    def test_only_one_review_path(self):
        p = argparse.ArgumentParser()
        add_review_options(p)
        args = p.parse_args(["--effort", "high"])
        args.context_head = "both.pt"
        args.profile = "sora"
        p.error = Mock(side_effect=ValueError)
        self.assertEqual(review_options(p, args), {"effort": "high"})
        for k, v in (
            ("profile", "haru"),
            ("adaptive", True),
            ("review", "test.pt"),
            ("links", "link.pt"),
            ("path", "loop"),
        ):
            with self.assertRaises(ValueError):
                review_options(p, argparse.Namespace(**{**vars(args), k: v}))
