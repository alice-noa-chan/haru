import unittest

import torch

from haru.architecture.peer_blend import PeerBlend, candidates
from haru.blend_transfer import assess, split_sources


class TransferTests(unittest.TestCase):
    def test_equal_sources_preserve_boundaries(self):
        rows = torch.arange(256).unsqueeze(1).expand(256, 128)
        parts = split_sources(dict(gold=rows))
        self.assertEqual(int(parts["pilot"]["gold"].max()), 127)
        self.assertEqual(int(parts["extra"]["gold"].min()), 128)
        with self.assertRaises(ValueError):
            split_sources(dict(gold=rows[:-1]))

    def test_halves_account_for_every_prediction(self):
        torch.manual_seed(57)
        draft = torch.randn(3, 256, 5)
        advice = torch.randn_like(draft)
        features, log_z = candidates(draft, advice)
        gold = torch.zeros(3, 256, dtype=torch.long)
        data = dict(**features, gold=gold, loss=log_z, gate=gold)
        report = assess(PeerBlend(), data)
        first, last = report["first"], report["last"]
        for key in ("changed", "fixes", "lost", "net"):
            self.assertEqual(report["all"][key], first[key] + last[key])
        self.assertAlmostEqual(report["all"]["delta"], (first["delta"] + last["delta"]) / 2)
