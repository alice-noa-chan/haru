import unittest

import torch

from haru.route_audit import count


class AuditTests(unittest.TestCase):
    def test_distinguishes_raw_only_and_blend_only(self):
        raw = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]])
        blend = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 0, 0]])
        top = torch.tensor([[0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [1, 1, 1, 1, 1]])
        data = dict(gold=torch.ones(3, dtype=torch.long), top=top, raw=raw, blended=blend, accepted=top != top[:, :1])
        result = count(data)
        self.assertEqual(result["raw_only"], 1)
        self.assertEqual(result["blend_only"], 1)
        self.assertEqual(result["available"]["gated"], dict(recoverable=1, at_risk=0))
        self.assertEqual(result["available"]["blended"]["at_risk"], 1)
        data["accepted"].zero_()
        with self.assertRaises(ValueError):
            count(data)
