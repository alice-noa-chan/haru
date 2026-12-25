import unittest

import torch

from haru.pilot_restart import command, compare, parser
from haru.v4_pilot import parser as pilot_parser


class PilotRestartTests(unittest.TestCase):
    def test_recovery_profiles_keep_historical_defaults_and_bound_the_scale_check(self):
        common = ["--data", "sample", "--output", "unused"]
        for extra, expected in [
            ([], ("sora", 64, 8, 0, 0, False)),
            (["--profile", "haru"], ("haru", 2, 2, 1, 64, True)),
            (["--small", "--profile", "haru-100m"], ("haru-100m", 2, 2, 1, 64, True)),
        ]:
            flags, updates = command(parser().parse_args(common + extra))
            args = pilot_parser().parse_args(flags[3:] + ["--output", "unused"])
            self.assertEqual(args.updates, updates)
            self.assertEqual(
                (args.profile, args.batch, updates, args.microbatch, args.loss_chunk, args.checkpoint_blocks), expected
            )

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
