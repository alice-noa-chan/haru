import unittest

import torch
from torch.nn import functional as F

from checks.scale_models import Transformer
from checks.scale_trial import loss, train
from haru.architecture import Config


class TrialTests(unittest.TestCase):
    def test_every_target_is_shifted_once_and_validation_is_separate(self):
        model = Transformer(Config(vocab=32, width=32, heads=4, kv_heads=4, layers=4, ffn=64))
        x = torch.randint(2, 32, (4, 4, 9))
        valid = torch.randint(2, 32, (5, 9))
        initial = valid.clone()
        logits = model(x[0, :, :-1])
        torch.testing.assert_close(loss(model, x[0]), F.cross_entropy(logits.transpose(1, 2), x[0, :, 1:]))
        result = train(model, x, {"story": valid})
        self.assertEqual([r["step"] for r in result["history"]], [0, 2, 4])
        self.assertTrue(torch.equal(initial, valid))
        self.assertGreater(result["max_gradient_norm"], 0)
