import unittest
from dataclasses import replace

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateDecoder, CandidateHead
from haru.candidate_trial import collect
from haru.width_trial import SOURCES, WIDTHS, edits, evaluate
from tests.test_reasoning import small_config


def example_heads():
    heads = {f"{source}_{n}": CandidateHead(source) for source in SOURCES for n in WIDTHS}
    with torch.no_grad():
        for head in heads.values():
            head.edit[-1].weight.normal_()
    return heads


class WidthTrialTests(unittest.TestCase):
    @torch.no_grad()
    def test_reports_match_both_decoders_and_ignore_outside_targets(self):
        torch.manual_seed(12)
        base = Decoder(replace(small_config(), vocab=64, layers=11)).eval()
        heads = example_heads()
        rows = torch.randint(0, 64, (6, 22))
        data = collect(base, rows, count=32)
        result = evaluate(heads, data, 21)
        self.assertGreater(result["tail"], 0)
        self.assertGreater(result["outside"], 0)
        for n in WIDTHS:
            model = CandidateDecoder(base, heads[f"combined_{n}"], count=n)
            for grouped in (False, True):
                logits = model(rows[:, :-1], guard=False, grouped=grouped)
                gold = rows[:, 1:]
                row = result["results"][("grouped_" if grouped else "combined_") + str(n)]
                self.assertAlmostEqual(
                    row["nll"], F.cross_entropy(logits.flatten(0, 1), gold.flatten()).item(), places=5
                )
                self.assertEqual(row["correct"], int((logits.argmax(-1) == gold).sum()))
        self.assertEqual(result["results"]["restricted_32"]["tail"]["delta"], 0)
        self.assertEqual(result["results"]["combined_16"]["tail"]["correct"], 0)

    def test_restriction_keeps_the_same_first_sixteen_score_differences(self):
        torch.manual_seed(71)
        scores = torch.randn(4, 32).log_softmax(1)
        changes = dict(edits(example_heads(), scores, torch.randn(4, 32, 16)))
        full = changes["combined_32"][:, :16]
        first = changes["restricted_32"]
        torch.testing.assert_close(full - full[:, :1], first - first[:, :1])
        torch.testing.assert_close((scores[:, :16] + first).logsumexp(1), scores[:, :16].logsumexp(1))
