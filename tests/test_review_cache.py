import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.reasoning import EFFORTS, PATHS, ReasoningDecoder
from haru.review_cache import ReviewCache
from tests.test_reasoning import small_config


class CacheTests(unittest.TestCase):
    def test_chunked_review_matches_full_prefix(self):
        torch.manual_seed(123)
        model = ReasoningDecoder(Decoder(small_config())).eval()
        ids = torch.randint(2, model.cfg.vocab, (2, 8))
        with torch.inference_mode():
            for path in PATHS:
                for effort in list(EFFORTS)[1:]:
                    cache = ReviewCache(model, effort, 8, path)
                    for start, stop in ((0, 4), (4, 7), (7, 8)):
                        actual = cache.step(ids[:, start:stop])
                        expected = model(ids[:, :stop], path=path, effort=effort)[:, -1]
                        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
                    with self.assertRaises(ValueError):
                        cache.step(ids[:, :1])
