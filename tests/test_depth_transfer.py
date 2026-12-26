import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.depth import DepthPolicy, routed_logits
from haru.architecture.reasoning import ReasoningDecoder
from haru.depth_transfer import batch_scores
from tests.test_reasoning import small_config


class DepthScoringTests(unittest.TestCase):
    @torch.no_grad()
    def test_all_options_use_only_their_prefix(self):
        model = ReasoningDecoder(Decoder(small_config())).eval()
        policy = DepthPolicy(32)
        rows = [([1, 2, 3, 4, 2, 3], 2, 0, 0, 3), ([4, 2, 7], 2, 0, 1, 2)]
        result, count = batch_scores(model, policy, rows)
        self.assertEqual(count, 5)
        for i, (tokens, start, *_) in enumerate(rows):
            expected = {key: 0.0 for key in result}
            for end in range(start, len(tokens)):
                prefix = torch.tensor([tokens[:end]])
                for key, effort in (("dense", "none"), ("fixed_1", "low"), ("fixed_2", "medium"), ("routed", None)):
                    logits = (
                        model(prefix, effort=effort)
                        if effort
                        else routed_logits(model, prefix, policy, cap="medium")[0]
                    )
                    expected[key] += float(logits[0, -1].log_softmax(-1)[tokens[end]])
            for key, value in expected.items():
                self.assertAlmostEqual(value, float(result[key][0][i]), places=5)
