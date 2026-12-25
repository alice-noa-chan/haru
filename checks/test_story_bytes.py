import math
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from checks.story_bytes import aligned, losses, split_story
from haru.architecture import Config, Decoder


class StoryBytesTests(unittest.TestCase):
    def test_match_text_with_different_token_boundaries(self):
        left = np.array([[2, 3, 4, 1, 0]])
        right = np.array([[5, 6, 7, 1, 0]])
        vocab = {2: "a", 3: "b", 4: "\u0120c", 5: "ab", 6: "\u0120", 7: "c"}
        starts, sizes = aligned([left, right], [vocab, vocab])
        self.assertEqual(starts, [[2], [1]])
        self.assertEqual(sizes.tolist(), [2])
        with self.assertRaisesRegex(ValueError, "different story"):
            aligned([left, right], [vocab, {**vocab, 7: "d"}])
        with self.assertRaisesRegex(ValueError, "start a token"):
            split_story(right[0], {5: "a", 6: "b\u0120", 7: "c"})

    def test_score_only_the_continuation(self):
        rows = np.array([[2, 3, 4, 1, 0], [5, 6, 7, 1, 0]], dtype="<u2")
        model = Decoder(Config(width=32, heads=4, kv_heads=2, vocab=16, ffn=64, layers=4)).eval()
        ids = torch.tensor(rows, dtype=torch.long)
        logits = model(ids[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
        expected = torch.stack((loss[0, 1], loss[1, :2].sum())) / math.log(2)
        for batch in (1, 2):
            np.testing.assert_allclose(losses(model, rows, [2, 1], batch), expected.detach().numpy(), rtol=1e-5)
