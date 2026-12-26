import unittest

import numpy as np
import torch

from haru.architecture import Decoder
from haru.architecture.reasoning import ReasoningDecoder
from haru.eval_reasoning import compare_tokens, token_scores, variants
from haru.v4_relations import score
from tests.test_reasoning import small_config


class EvaluationTests(unittest.TestCase):
    def test_masked_scores_and_common_baseline(self):
        model = ReasoningDecoder(Decoder(small_config())).eval()
        rows = np.array([[1, 3, 4, 1, 0], [1, 2, 1, 0, 0]])
        baseline = token_scores(model, rows, 0, dict(effort="none"))
        scores = dict(variants())
        self.assertEqual(len(scores), 14)
        for options in scores.values():
            result = compare_tokens(*token_scores(model, rows, 0, options), baseline)
            self.assertEqual(result["tokens"], 5)
            self.assertEqual(result["correct"], int(baseline[1].sum()) + result["fixes"] - result["regressions"])
        questions = [([1, 3, 4], 2), ([1, 3, 5], 2)] * 2
        torch.testing.assert_close(score(model, questions, effort="none"), score(model.base, questions, False))
        self.assertTrue(torch.isfinite(score(model, questions, **scores["hybrid-adaptive-xhigh"])).all())
