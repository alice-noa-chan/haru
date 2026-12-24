import unittest

import torch

from haru.architecture import Decoder
from haru.profiles import load_profile
from haru.v4_trial import profile


class Profiles(unittest.TestCase):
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
