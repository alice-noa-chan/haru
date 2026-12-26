import unittest
from dataclasses import replace

import torch

from haru.architecture import Decoder
from haru.architecture.auxiliary import ARMS
from haru.aux_public import batch_scores
from tests.test_reasoning import small_config


class AuxiliaryPublicTests(unittest.TestCase):
    @torch.no_grad()
    def test_all_paths_use_only_the_ordinary_decoder(self):
        torch.manual_seed(124)
        models = {name: Decoder(replace(small_config(), layers=11)).eval() for name in ("dense", *ARMS)}
        rows = [([9, 4, 3, 9, 4], 2), ([5, 3, 4, 7], 2)]
        scores, count = batch_scores(models, rows)
        self.assertEqual(count, 5)
        self.assertEqual(set(scores), set(models))
        for name, model in models.items():
            totals, edits = scores[name]
            self.assertEqual(edits, 0)
            for index, (tokens, start) in enumerate(rows):
                expected = 0
                for pos in range(start, len(tokens)):
                    logits = model(torch.tensor([tokens[:pos]]))
                    expected += logits[0, -1].log_softmax(0)[tokens[pos]].item()
                self.assertAlmostEqual(expected, totals[index].item(), places=5)
