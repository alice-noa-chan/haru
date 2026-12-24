import unittest

import torch

from haru.pilot_restart import compare


class PilotRestartTests(unittest.TestCase):
    def test_audit_needs_every_weight_and_matching_identity(self):
        a = dict(identity={"order": "a"}, completed=8, model={"w": torch.ones(2)})
        self.assertEqual(compare(a, a)["changed"], [])
        b = dict(a, model={"w": torch.zeros(2)})
        self.assertEqual(compare(a, b), dict(tensors=1, changed=["w"], max_error=1.0))
        for bad in (
            dict(a, identity={}),
            dict(a, completed=4),
            dict(a, model={}),
            dict(a, model={"w": torch.full((2,), float("nan"))}),
        ):
            with self.assertRaises(ValueError):
                compare(a, bad)
