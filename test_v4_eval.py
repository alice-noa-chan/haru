import unittest

import torch

from haru.architecture.reasoning import ReasoningDecoder
from haru.v4_data import fit
from haru.v4_eval import PilotLM
from haru.v4_model import Config, Decoder


class ScoringTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def assert_score(self, score, logits, answer):
        # Sum the individual token losses in the same order as the harness.
        losses = torch.nn.functional.cross_entropy(logits, torch.tensor(answer), reduction="none")
        self.assertAlmostEqual(score, -losses.sum().item(), places=5)

    def test_review_scores_only_answer_tokens(self):
        tok = fit(["foo bar"], 258)
        model = ReasoningDecoder(Decoder(Config(width=16, heads=2, kv_heads=1, layers=4, ffn=16, vocab=258)))
        opts = dict(effort="medium", path="hybrid", adaptive=True)
        lm = PilotLM(model, tok, reasoning=opts)
        rows = [(None, [1, 2], [3, 4]), (None, [5], [6])]
        for (_, prefix, answer), (value, _) in zip(rows, lm._loglikelihood_tokens(rows), strict=True):
            ids = torch.tensor([prefix + answer])
            logits = model(ids[:, :-1], **opts)[0, -len(answer) :]
            self.assert_score(value, logits, answer)

    def test_scores(self):
        tok = fit(["foo bar"], 258)
        m = Decoder(Config(width=16, heads=2, kv_heads=1, layers=4, ffn=16, vocab=258, context=8))
        lm = PilotLM(m, tok, batch_size=2)
        rows = [(None, list(range(13)), [14]), (None, [1], [2] * 8), (None, [1, 2], [3, 4])]
        self.assertEqual(lm._loglikelihood_tokens([]), [])
        with self.assertRaisesRegex(ValueError, "nonempty prefix"):
            lm._loglikelihood_tokens([(None, [], [1])])

        scores = lm._loglikelihood_tokens(rows)
        for (_, prefix, answer), (score, match) in zip(rows, scores):
            ids = torch.tensor([(prefix + answer)[-9:]])
            logits = m(ids[:, :-1])[0, -len(answer) :]
            self.assert_score(score, logits, answer)
            self.assertEqual(match, logits.argmax(-1).tolist() == answer)
        with self.assertRaises(ValueError):
            lm._loglikelihood_tokens([(None, [1], [1] * 9)])
