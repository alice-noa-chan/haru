import json
import tempfile
import unittest
from pathlib import Path

from checks.main_story import monitor, schedule
from checks.scale_models import Transformer
from haru.architecture import Config
from haru.v4_pilot import parser


class MainTests(unittest.TestCase):
    def test_full_batch_budget_and_resume_settings(self):
        args = parser().parse_args(schedule("data", "out", 1983041, True))
        self.assertTrue(args.resume)
        self.assertEqual(args.profile, "haru")
        large = parser().parse_args(schedule("data", "out", 1983030, profile="haru_large"))
        self.assertEqual(large.profile, "haru_large")
        with self.assertRaises(ValueError):
            schedule("data", "out", 1983030, profile="haru-100m")
        self.assertEqual(args.updates, 30985)
        self.assertEqual(large.updates, 30984)
        self.assertEqual(args.warmup, 620)
        self.assertEqual(args.batch, args.microbatch)
        self.assertEqual(1983041 - args.batch * args.updates, 1)

    def test_monitor_restores_training_mode(self):
        model = Transformer(Config(vocab=32, width=32, heads=4, kv_heads=4, ffn=64, layers=4))
        with tempfile.TemporaryDirectory() as tmp:
            monitor(Path(tmp), dict(vocab="test", requests=[([2], [3])], prompts=[[2]]))(model, 7)
            self.assertTrue(model.training)
            report = json.loads((Path(tmp) / "questions-7.json").read_bytes())
            self.assertEqual(len(report["7"]["means"]), 1)
            self.assertEqual(report["7"]["vocab"], "test")
            self.assertTrue(all(p.grad is None for p in model.parameters()))
