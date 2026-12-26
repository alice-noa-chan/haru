import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import SOURCES, CandidateDecoder, CandidateHead
from haru.candidate_public import load_heads, score_batch
from haru.gate_transfer import TASKS, subset
from haru.reasoning_io import digest
from tests.test_reasoning import small_config


class PublicTests(unittest.TestCase):
    @torch.inference_mode()
    def test_scoring_matches_direct_prefixes(self):
        torch.manual_seed(871)
        base = Decoder(replace(small_config(), layers=11)).eval()
        head = CandidateHead("combined")
        head.edit[-1].weight.normal_()
        model = CandidateDecoder(base, head)
        rows = [([3, 5, 7, 9, 3, 4], 3), ([8, 3, 8, 3], 2)]
        report, count = score_batch(base, {"combined": head}, rows, include_groups=True)
        self.assertEqual(count, 5)
        for index, (ids, start) in enumerate(rows):
            for name in ("dense", "combined", "combined_guard", "grouped", "grouped_guard"):
                total = 0
                for pos in range(start, len(ids)):
                    prefix = torch.tensor([ids[:pos]])
                    if name == "dense":
                        output = base(prefix)
                    else:
                        output = model(prefix, guard=name.endswith("_guard"), grouped=name.startswith("grouped"))
                    total += output[0, -1].log_softmax(0)[ids[pos]].item()
                self.assertAlmostEqual(report[name][0][index].item(), total, places=5)

    def test_replication_uses_disjoint_questions(self):
        for task in TASKS:
            first = set(subset(task, 900, 128, confirm=True))
            other = set(subset(task, 900, 160))
            self.assertEqual(len(first | other), 288)

    def test_reader_identity_and_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binding = {"seed": 1}
            report = dict(binding=binding, heads={})
            for name in SOURCES:
                path = root / f"{name}.pt"
                torch.save(dict(binding=binding, source=name, head=CandidateHead(name).state_dict()), path)
                report["heads"][name] = dict(sha256=digest(path))
            (root / "english.json").write_text(json.dumps(report), encoding="utf8")
            self.assertEqual(tuple(load_heads(root, binding)), SOURCES)
            with self.assertRaises(ValueError):
                load_heads(root, {"seed": 2})
            path.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                load_heads(root, binding)
