import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateDecoder
from haru.reasoning_io import digest
from haru.width_public import load_heads, score_batch
from tests.test_reasoning import small_config
from tests.test_width_trial import example_heads


class WidthPublicTests(unittest.TestCase):
    @torch.no_grad()
    def test_answer_scores_match_incremental_logits(self):
        torch.manual_seed(39)
        base = Decoder(replace(small_config(), layers=11, vocab=64)).eval()
        heads = example_heads()
        rows = [([3, 5, 7, 8, 5], 2), ([5, 2, 1, 9], 2)]
        scores, count = score_batch(base, heads, rows)
        self.assertEqual(count, 5)
        for n in (16, 32):
            name = f"combined_{n}"
            model = CandidateDecoder(base, heads[name], count=n)
            for index, (ids, start) in enumerate(rows):
                for grouped in (False, True):
                    total = 0
                    for pos in range(start, len(ids)):
                        prefix = torch.tensor([ids[:pos]])
                        logits = model(prefix, guard=False, grouped=grouped)
                        total += logits[0, -1].log_softmax(0)[ids[pos]].item()
                    self.assertAlmostEqual(
                        scores[f"grouped_{n}" if grouped else name][0][index].item(), total, places=5
                    )

    def test_reviewer_identity_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "heads.pt"
            heads = example_heads()
            binding = dict(seed=1)
            torch.save(
                dict(binding=binding, training="rows", heads={k: h.state_dict() for k, h in heads.items()}), path
            )
            report = dict(binding=binding, weights=digest(path), splits=dict(fit="rows"))
            (root / "trial.json").write_text(json.dumps(report), encoding="utf8")
            loaded = load_heads(root, binding)
            for name, head in loaded.items():
                torch.testing.assert_close(head.mask, heads[name].mask)
                torch.testing.assert_close(head.edit[-1].weight, heads[name].edit[-1].weight)
            with self.assertRaises(ValueError):
                load_heads(root, dict(seed=2))
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_heads(root, binding)
