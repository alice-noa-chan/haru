import unittest

import torch

from checks.scale_models import Study, Transformer, build, linear_weights, shapes
from haru.architecture import Config
from haru.profiles import load_profile


class ScaleTests(unittest.TestCase):
    def test_study_weights_cannot_claim_the_release_profile(self):
        with torch.device("meta"):
            for name in shapes():
                study = Study(name)
                self.assertEqual(study.build().cfg, study.config)
                self.assertEqual(study.identity()["profile"], "study-" + name)

    def test_control_has_identical_linear_work_and_matching_parameter_count(self):
        with torch.device("meta"):
            models = {key: build(key) for key in shapes()}
        counts = {k: sum(p.numel() for p in m.parameters()) for k, m in models.items()}
        self.assertEqual(linear_weights(models["transformer"]), linear_weights(models["20m"]))
        self.assertLess(abs(counts["transformer"] - counts["20m"]), 1000)
        for name, size in [("20m", 20), ("50m", 50), ("100m", 100)]:
            self.assertLess(abs(counts[name] / 1e6 - size), 1.5)
        self.assertEqual(models["100m"].cfg, load_profile("haru-100m").config)
        self.assertEqual({m.cfg.vocab for m in models.values()}, {16384})

    def test_baseline_cannot_see_later_tokens_and_has_finite_gradients(self):
        cfg = Config(vocab=64, width=32, heads=4, kv_heads=4, layers=4, ffn=72)
        model = Transformer(cfg)
        ids = torch.randint(2, 64, (2, 12))
        logits = model(ids)
        torch.testing.assert_close(model(ids[:, :6]), logits[:, :6])
        torch.testing.assert_close(model(ids, positions=(slice(None), -1)), logits[:, -1])
        logits.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
