import unittest

import numpy as np
import torch

from haru.v4_model import Config, Decoder
from haru.v4_segments import batches, layout


class SegmentTest(unittest.TestCase):
    def test_every_transition_once(self):
        for size in (0, 1, 63, 64, 65, 255, 256, 257, 319, 320, 511, 512, 513):
            doc = list(range(2, size + 2))
            observed = []
            for x, y in batches([doc], 1, eos=1, pad=0):
                self.assertEqual(x.shape, y.shape)
                self.assertEqual(x.shape[1] % 64, 0)
                observed.extend(zip(x[y != -100].tolist(), y[y != -100].tolist(), strict=True))
            self.assertEqual(observed, list(zip(doc, (doc + [1])[1:], strict=True)))

    def test_partial_batches_and_document_boundaries(self):
        docs = [[2, 3], [4], [5, 6, 7]]
        rows = list(batches(docs, 2, eos=1, pad=0, length=8, multiple=4))
        self.assertEqual([len(x) for x, _ in rows], [2, 1])
        np.testing.assert_array_equal(rows[0][1], [[3, 1, -100, -100], [1, -100, -100, -100]])
        np.testing.assert_array_equal(rows[1][0], [[5, 6, 7, 0]])
        with self.assertRaises(ValueError):
            list(layout(5, 15, 4))

    def test_right_padding_preserves_causal_scores(self):
        model = Decoder(Config(width=16, heads=2, kv_heads=1, layers=4, ffn=16, vocab=16)).eval()
        x, y = next(batches([[2, 3, 4]], 1, eos=1, pad=0, length=8, multiple=4))
        logits = model(torch.from_numpy(x))
        raw = model(torch.tensor([[2, 3, 4]]))
        torch.testing.assert_close(logits[:, :3], raw)
        loss = torch.nn.functional.cross_entropy
        torch.testing.assert_close(loss(logits[0], torch.from_numpy(y[0])), loss(raw[0], torch.tensor([3, 4, 1])))
