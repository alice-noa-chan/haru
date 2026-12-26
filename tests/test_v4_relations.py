import unittest

import torch

from haru.v4_data import fit
from haru.v4_model import Config, Decoder
from haru.v4_relations import encode_pair, metrics, pairs, score


class Relations(unittest.TestCase):
    def test_counts(self):
        full = torch.tensor([[[2, 0], [0, 1]], [[1, 0], [2, 1]]])
        report = metrics(full, full.flip(2))
        self.assertEqual((report["correct"], report["strict"], report["fixes"], report["regressions"]), (3, 1, 3, 1))

    def test_windows(self):
        tok = fit(["hello"], 258)
        m = Decoder(Config(width=16, heads=2, kv_heads=1, layers=4, vocab=258, ffn=16))
        for _, prompts, choices in pairs(1, 42):
            rows = list(encode_pair(tok, prompts, choices))
            out = score(m, rows, False)
            for pred, (ids, start) in zip(out.flatten(), rows):
                expected = -torch.nn.functional.cross_entropy(
                    m(torch.tensor([ids[:-1]]))[0, start - 1 :], torch.tensor(ids[start:])
                )
                torch.testing.assert_close(pred, expected)
