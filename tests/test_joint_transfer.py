import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.gate_transfer import evaluate_batches
from haru.joint_eval import predictions
from haru.joint_transfer import batch_scores
from haru.joint_trial import ARMS, make_arm
from tests.test_reasoning import small_config


class JointTransferTests(unittest.TestCase):
    @torch.no_grad()
    def test_score_each_prefix_without_padding_or_future_answers(self):
        base = Decoder(small_config())
        models = {k: make_arm(base, k, 7) for k in ARMS}
        models["middle"].reader.edit[-1].weight.normal_()
        rows = [([1, 5, 9, 8, 7, 2], 3, 0, 0, 1), ([4, 2, 1], 2, 0, 1, 1)]
        scores, n = batch_scores(models, rows)
        self.assertEqual(n, 4)
        for i, (seq, start, *_) in enumerate(rows):
            sums = dict.fromkeys(scores, 0.0)
            for end in range(start, len(seq)):
                for key, logits in predictions(models, torch.tensor([seq[:end]])):
                    sums[key] += float(F.log_softmax(logits[0, -1], 0)[seq[end]])
            for key, v in sums.items():
                self.assertAlmostEqual(v, float(scores[key][0][i]), places=5)

    def test_reference_uses_own_predictions(self):
        tok = SimpleNamespace(encode=lambda s: SimpleNamespace(ids=list(range(len(s)))))

        def scores(rows):
            return {
                "dense": (torch.tensor([1.0, 0.0]), 0),
                "middle": (torch.tensor([1.0, 0.0]), 2),
                "middle_off": (torch.tensor([0.0, 1.0]), 0),
            }, 2

        result = evaluate_batches(tok, [("q", ["a", "b"], 0)], scores, references={"middle": "middle_off"})
        self.assertEqual(result["results"]["middle"]["fixes"], 0)
        self.assertEqual(result["paired"]["middle"]["fixes"], 1)
