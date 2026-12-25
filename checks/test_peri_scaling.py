import unittest

import torch

from checks.peri_scaling import RATES, SEEDS, planned_shapes, trial, widen
from checks.peri_summary import summarize
from haru.architecture import Config, Decoder
from haru.architecture.peri import PeriDecoder


class PeriScalingTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config(vocab=64, width=32, heads=4, kv_heads=2, layers=4, ffn=64, context=32)
        torch.manual_seed(43)
        self.ids = torch.randint(2, 64, (2, 13))

    def test_width_preserves_depth_head_geometry_and_context(self):
        larger = widen(self.cfg, 3)
        self.assertEqual(larger.width // larger.heads, self.cfg.width // self.cfg.heads)
        self.assertEqual(larger.heads // larger.kv_heads, self.cfg.heads // self.cfg.kv_heads)
        self.assertEqual((larger.layers, larger.vocab, larger.context), (4, 64, 32))
        for factor in (0, -1, 1.25, True):
            with self.assertRaises(ValueError):
                widen(self.cfg, factor)

    def test_summary_requires_matched_streams_and_counts_failed_trials(self):
        header = dict(tokenizer="fixed", targets_per_run=512, unit="nats", shapes_only=[])
        first, follow = dict(header, runs=[]), dict(header, runs=[])
        for width, rates in ((128, (*RATES, 0.0032, 0.0064)), (256, RATES), (384, RATES)):
            for rate in rates:
                for variant in ("Decoder", "PeriDecoder"):
                    for seed in SEEDS:
                        record = dict(
                            width=width,
                            rate=rate,
                            variant=variant,
                            seed=seed,
                            stream=str(seed),
                            parameters=3,
                            clipped=1,
                            max_gradient=2,
                            curve=[dict(mean=1.0, step=4)],
                        )
                        group = first if rate in RATES and width < 384 else follow
                        group["runs"].append(record)
        first["runs"][0]["failure"] = "nonfinite"
        result = summarize(first, follow)
        self.assertEqual(result["runs"], 44)
        self.assertEqual(result["results"][0]["Decoder"]["failed_seeds"], [SEEDS[0]])
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(first, dict(follow, runs=follow["runs"][:-1]))
        follow["runs"][0]["stream"] = "unexpected"
        with self.assertRaisesRegex(ValueError, "stream"):
            summarize(first, follow)

    def test_counts_match_all_the_norms_and_limit(self):
        rows = planned_shapes()
        self.assertEqual(rows[0]["Decoder"], 98_752_000)
        for row in rows:
            self.assertEqual(row["PeriDecoder"] - row["Decoder"], (2 * row["layers"] + 1) * row["width"])
        size = sum(p.numel() for p in PeriDecoder(self.cfg).parameters())
        with self.assertRaises(ValueError):
            PeriDecoder(self.cfg, parameter_limit=size)

    def test_same_initial_projections_and_causal_cached_output(self):
        torch.manual_seed(65)
        reference = Decoder(self.cfg)
        torch.manual_seed(65)
        model = PeriDecoder(self.cfg).eval()
        torch.testing.assert_close(model.embedding.weight, reference.embedding.weight)
        for old, new in zip(reference.blocks, model.blocks, strict=True):
            torch.testing.assert_close(old.out.weight, new.out[0].weight)
            torch.testing.assert_close(old.down.weight, new.down[0].weight)
        logits = model(self.ids)
        self.assertFalse(torch.equal(logits, reference(self.ids)))
        cache = model.new_cache()
        for start, end in ((0, 6), (6, 7), (7, 13)):
            torch.testing.assert_close(cache.step(self.ids[:, start:end]), logits[:, end - 1], atol=1e-5, rtol=1e-5)

    def test_checkpointed_training_updates_the_extra_scales(self):
        model = PeriDecoder(self.cfg, checkpoint_blocks=True)
        model(self.ids).square().mean().backward()
        extra = [model.embedding_norm, model.blocks[-1].out[-1], model.blocks[-1].down[-1]]
        for layer in extra:
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum(), 0)
        result = trial(PeriDecoder, self.cfg, self.ids.repeat(4, 1, 1), {"held": self.ids}, 0.001, 7)
        self.assertEqual([point["step"] for point in result["curve"]], [2, 4])
