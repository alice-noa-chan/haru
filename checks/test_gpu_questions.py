import unittest

import torch

from checks.gpu_questions import score, vocabulary
from checks.scale_models import Transformer
from haru.architecture import Config


class QuestionTests(unittest.TestCase):
    def test_question_sets_are_bound_to_different_vocabularies(self):
        self.assertNotEqual(vocabulary("haru")[1], vocabulary("haru_large")[1])
        with self.assertRaises(ValueError):
            vocabulary("sora")

    def test_eos_stops_without_emitting_padding(self):
        model = Transformer(Config(vocab=16, width=32, heads=4, kv_heads=4, ffn=48, layers=4))
        with torch.no_grad():
            model.embedding.weight.zero_()
        result = score(model, dict(requests=[([2, 3], [4, 5])], prompts=[[2, 3]]))
        self.assertEqual(result["tails"], [[]])
        self.assertAlmostEqual(result["means"][0], -torch.log(torch.tensor(16.0)).item(), places=5)
