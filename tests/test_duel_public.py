import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateHead
from haru.architecture.duel import SOURCES, Duel, DuelDecoder
from haru.duel_public import load_duels, proposals
from haru.reasoning_io import digest
from haru.width_public import score_batch
from tests.test_reasoning import small_config


class PublicDuelTests(unittest.TestCase):
    @torch.no_grad()
    def test_incremental_scores(self):
        torch.manual_seed(95)
        base = Decoder(replace(small_config(), layers=11, vocab=64)).eval()
        wide = CandidateHead("combined")
        wide.edit[-1].weight.normal_()
        heads = {k: Duel(k) for k in SOURCES}
        heads["combined"].network[-1].weight.normal_()
        rows = [([3, 4, 9, 7, 6], 2), ([7, 9, 3, 1], 2)]
        scores, n = score_batch(base, (heads, wide), rows, proposals=proposals)
        self.assertEqual(n, 5)
        for name, extra in (("combined", None), ("merged", wide)):
            model = DuelDecoder(base, heads["combined"], extra)
            for i, (ids, start) in enumerate(rows):
                total = 0
                for pos in range(start, len(ids)):
                    logits = model(torch.tensor([ids[:pos]]))
                    total += logits[0, -1].log_softmax(0)[ids[pos]].item()
                self.assertAlmostEqual(total, scores[name][0][i].item(), places=5)

    def test_refuse_a_different_width_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trial = root / "trial.json"
            trial.write_text("{}", encoding="utf8")
            binding = dict(seed=1)
            info = dict(binding=binding, trial=digest(trial))
            path = root / "duel.pt"
            torch.save(dict(info=info, heads={k: Duel(k).state_dict() for k in SOURCES}), path)
            (root / "duel.json").write_text(json.dumps(dict(**info, weights=digest(path))), encoding="utf8")
            self.assertEqual(set(load_duels(root, binding)), set(SOURCES))
            trial.write_text('{"seed":2}', encoding="utf8")
            with self.assertRaises(ValueError):
                load_duels(root, binding)
