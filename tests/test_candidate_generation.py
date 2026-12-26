import unittest
from dataclasses import replace

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateHead
from haru.candidate_generation import compare
from tests.test_reasoning import small_config


class GenerationTests(unittest.TestCase):
    @torch.no_grad()
    def test_closed_guard_preserves_dense_rollout(self):
        torch.manual_seed(12)
        base = Decoder(replace(small_config(), layers=11)).eval()
        heads = {k: CandidateHead(k) for k in ("draft", "combined")}
        for head in heads.values():
            head.error[-1].weight.zero_()
            head.error[-1].bias.fill_(-1)
            # Favor lower-ranked tokens so the unguarded branch changes its continuation.
            head.edit[0].weight.zero_()
            head.edit[0].bias.zero_()
            head.edit[0].weight[0, 0] = 20
            head.edit[-1].weight[0, 0] = 1
        prompts = torch.tensor([[6, 4, 5], [6, 4, 8]])
        results = compare(base, heads, prompts, 0, 1, steps=6)
        self.assertEqual(results["draft_guard"], results["dense"])
        self.assertEqual(results["combined_guard"], results["dense"])
        self.assertGreater(results["combined"]["changed"], 0)
        self.assertEqual(len(results["dense"]["per_prompt"]), 2)
