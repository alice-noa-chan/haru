import unittest

import torch

from haru.v4_data import fit
from haru.v4_eval import PilotLM
from haru.v4_model import Config, Decoder


class ScoringTest(unittest.TestCase):
    def test_scores(self):
        tok = fit(["foo bar"], 258)
        m = Decoder(Config(width=16, heads=2, kv_heads=1, layers=4, ffn=16, vocab=258, context=8))
        lm = PilotLM(m, tok, batch_size=2)
        rows = [(None, list(range(13)), [14]), (None, [1], [2] * 8), (None, [1, 2], [3, 4])]
        self.assertEqual(lm._loglikelihood_tokens([]), [])
        scores = lm._loglikelihood_tokens(rows)
        for (_, prefix, answer), (score, match) in zip(rows, scores):
            ids = torch.tensor([(prefix + answer)[-9:]])
            logits = m(ids[:, :-1])[0, -len(answer) :]
            expected = -torch.nn.functional.cross_entropy(logits, torch.tensor(answer), reduction="sum")
            self.assertAlmostEqual(score, expected.item(), places=5)
            self.assertEqual(match, logits.argmax(-1).tolist() == answer)
        with self.assertRaises(ValueError):
            lm._loglikelihood_tokens([(None, [1], [1] * 9)])
