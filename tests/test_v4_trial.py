import unittest
from pathlib import Path

import torch

from haru.v4_model import Decoder
from haru.v4_trial import settings


class TrialTest(unittest.TestCase):
    def test_plan(self):
        with torch.device("meta"):
            for name in [
                "wide-adam",
                "eleven-muon",
                "wide-muon",
                "dense-muon",
                "wide-control",
                "wide-loop",
                "wide-hunsu",
                "wide-edit",
                "wide-value",
                "wide-fixed",
            ]:
                args, cfg = settings(Path("data"), Path("out"), name, 1337, 320, False)
                self.assertLess(sum(p.numel() for p in Decoder(cfg).parameters()), 20000000)
                self.assertEqual(args.batch * args.stop_after * 256, 5242880)
                self.assertEqual(args.muon_lr == 0, name == "wide-adam")
                self.assertEqual(bool(args.review_every), name == "wide-edit")
        for until in [0, 6105]:
            with self.assertRaises(ValueError):
                settings(Path("data"), Path("out"), "wide-muon", 1337, until, False)
