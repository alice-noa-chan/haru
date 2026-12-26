import unittest
from dataclasses import asdict

import torch

from haru.architecture import Decoder
from haru.profiles import DENSE_PROFILES, PILOTS, checkpoint_decoder, load_profile, verify_profile_data
from haru.v4_trial import profile


class Profiles(unittest.TestCase):
    def test_haru_stays_small_and_old_large_checkpoints_keep_their_meaning(self):
        small = load_profile("haru")
        large = load_profile("haru_large")
        self.assertEqual(large, load_profile("haru-100m"))
        self.assertEqual(large.identity()["profile"], "haru_large")
        legacy = dict(large.identity(), profile="haru-100m", name="Haru-100M-study")
        self.assertTrue(large.matches_identity(legacy))
        self.assertFalse(large.matches_identity(dict(legacy, language="en")))
        self.assertFalse(small.matches_identity(legacy))
        with torch.device("meta"):
            self.assertEqual(sum(p.numel() for p in small.build().parameters()), 19_358_528)
            self.assertLess(sum(p.numel() for p in small.build(reasoning=True).parameters()), 20_000_000)
            restored = checkpoint_decoder(dict(product=legacy, config=asdict(large.config)))
            self.assertEqual(restored.cfg, large.config)
        hashes = {"train.bin": "a", "valid.bin": "b", "tokenizer.json": "c"}
        data = dict(profile="haru-100m", vocab=16384, length=256, sha256=hashes, pad_id=0)
        verify_profile_data(large, data, hashes)
        with self.assertRaises(ValueError):
            verify_profile_data(small, data, hashes)

    def test_only_matching_named_weights_can_use_the_larger_limit(self):
        large = load_profile("haru-100m")
        identity = dict(product=large.identity(), config=asdict(large.config))
        with torch.device("meta"):
            model = checkpoint_decoder(identity)
            self.assertEqual(sum(p.numel() for p in model.parameters()), 98_752_000)
            with self.assertRaisesRegex(ValueError, "20,000,000"):
                checkpoint_decoder(dict(config=identity["config"]))
            with self.assertRaisesRegex(ValueError, "dimensions"):
                checkpoint_decoder(dict(identity, config=asdict(load_profile("haru").config)))
            with self.assertRaisesRegex(ValueError, "Unknown"):
                checkpoint_decoder(dict(identity, product=load_profile("scale-100m").identity()))

    def test_larger_studies_share_dimensions_but_keep_separate_data(self):
        shape = load_profile("scale-100m").config
        self.assertNotIn("scale-100m", DENSE_PROFILES)
        hashes = {"train.bin": "a", "valid.bin": "b", "tokenizer.json": "c"}
        for key in PILOTS:
            profile = load_profile(key + "-100m")
            self.assertEqual(profile.config, shape)
            self.assertEqual(profile.language, load_profile(key).language)
            self.assertEqual(profile.parameter_limit, 100_000_000)
            data = dict(profile=profile.key, vocab=16384, length=2048, sha256=hashes)
            if key == "haru":
                data["pad_id"] = 0
            verify_profile_data(profile, data, hashes)
            for other in (dict(data, profile=key), dict(data, vocab=8192), dict(data, length=2049)):
                with self.assertRaises(ValueError):
                    verify_profile_data(profile, other, hashes)

    def test_same_decoder_separate_products(self):
        a, b = load_profile("haru"), load_profile("sora")
        self.assertEqual(a.config, b.config)
        self.assertEqual(b.config, profile("eleven-muon"))
        self.assertNotEqual(a.identity(), b.identity())
        self.assertEqual((a.language, b.language), ("ko", "en"))
        with torch.device("meta"):
            self.assertEqual(sum(p.numel() for p in b.build().parameters()), 19358528)

    def test_size_limit_is_explicit(self):
        larger = load_profile("scale-100m")
        with torch.device("meta"):
            with self.assertRaises(ValueError):
                Decoder(larger.config)
            count = sum(p.numel() for p in larger.build().parameters())
            self.assertEqual(count, 98_752_000)
            reviewed = larger.build(reasoning=True)
            self.assertEqual(sum(p.numel() for p in reviewed.parameters()), 99_711_105)
            self.assertEqual(reviewed.hunsu.review.c.width, 256)
        with self.assertRaises(ValueError):
            load_profile("../other")
