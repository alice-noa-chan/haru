import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateHead
from haru.architecture.value import ValueDecoder, ValueReview
from haru.reasoning_io import digest
from haru.value_public import load_rules, score_batch
from tests.test_reasoning import small_config


class ValuePublicTests(unittest.TestCase):
    @torch.no_grad()
    def test_batched_scoring_matches_direct_prefixes(self):
        torch.manual_seed(61)
        review = ValueReview(CandidateHead("combined"))
        review.head.edit[-1].weight.normal_()
        for depth, rule in review.rules.items():
            rule.weights.bias.copy_(torch.tensor([int(depth), 2 * int(depth)]))
        model = ValueDecoder(Decoder(replace(small_config(), layers=11)), review).eval()
        rows = [([3, 5, 7, 3, 9], 2), ([7, 4, 4, 5], 2)]
        scores, count = score_batch(model, 1.02, rows)
        self.assertEqual(count, 5)
        for i, (ids, start) in enumerate(rows):
            for name in ("dense", "low", "medium", "high", "xhigh"):
                total = 0
                for pos in range(start, len(ids)):
                    prefix = torch.tensor([ids[:pos]])
                    out = model(prefix, effort="none" if name == "dense" else name)
                    total += out[0, -1].log_softmax(0)[ids[pos]].item()
                self.assertAlmostEqual(scores[name][0][i].item(), total, places=5)

    def test_reject_wrong_seed_and_modified_rules(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            head = CandidateHead("combined")
            path = root / "rules.pt"
            info = dict(seed=1337)
            torch.save(dict(info=info, scale=1.0, rules=ValueReview(head).rules.state_dict()), path)
            report = dict(info=info, scale=1.0, rules=digest(path))
            (root / "trial.json").write_text(json.dumps(report), encoding="utf8")
            self.assertEqual(load_rules(root, head, info)[1], 1)
            with self.assertRaises(ValueError):
                load_rules(root, head, dict(seed=1338))
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_rules(root, head, info)
