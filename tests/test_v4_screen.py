import unittest

import torch

from haru.v4_model import Decoder
from haru.v4_screen import CANDIDATES, summarize


class ScreenTest(unittest.TestCase):
    def test_sizes(self):
        with torch.device("meta"):
            for c in CANDIDATES.values():
                count = sum(p.numel() for p in Decoder(c).parameters())
                self.assertTrue(19_000_000 < count < 20_000_000)

    def test_match(self):
        row = dict(
            seed=1,
            order_sha256="same",
            tokens=100,
            batch=8,
            source={},
            validation_rows=4,
            lr=0.001,
            device="T4",
            precision="fp16",
            backend="efficient",
            final_nll=4.0,
            bypass_nll=4.5,
            tokens_per_second=123,
        )
        self.assertEqual(summarize({"a": [row], "b": [row]})["b"]["bypass_cost"], 0.5)
        for field in ("order_sha256", "tokens", "seed", "source", "batch", "validation_rows"):
            with self.assertRaises(ValueError):
                summarize({"a": [row], "b": [{**row, field: "different"}]})
