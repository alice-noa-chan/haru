import unittest
from dataclasses import replace

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateHead
from haru.architecture.reasoning import EFFORTS
from haru.architecture.value import ValueDecoder, ValueReview
from haru.value_generate import compare
from tests.test_reasoning import small_config


class GenerationTests(unittest.TestCase):
    @torch.no_grad()
    def test_rejected_edits_preserve_dense_continuations_at_every_effort(self):
        torch.manual_seed(39)
        head = CandidateHead("combined")
        head.edit[-1].weight.normal_()
        base = Decoder(replace(small_config(), layers=11))
        model = ValueDecoder(base, ValueReview(head)).eval()
        prompts = torch.tensor([[6, 4, 5], [7, 4, 2]])
        results = compare(model, prompts, 0, 1)
        self.assertEqual(set(results), set(EFFORTS))
        for result in results.values():
            self.assertEqual(result, results["none"])
            self.assertEqual(len(result["per_prompt"]), 2)
