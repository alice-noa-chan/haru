import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.stopping import JointPeerDecoder
from haru.architecture.teaching import losses
from haru.paired_eval import evaluate, fit_rules
from tests.test_reasoning import small_config


class EvalTests(unittest.TestCase):
    @torch.no_grad()
    def test_stopping_and_paired_metrics_match_direct_decoder(self):
        torch.manual_seed(289)
        base = Decoder(small_config()).eval()
        model = JointPeerDecoder(base, Peer(base, channels=16)).eval()
        control = Decoder(small_config()).eval()
        fit_rules(model, torch.randint(0, 32, (5, 9)))
        rows = torch.randint(0, 32, (4, 9))
        report = evaluate(model, control, rows)
        output, used = model(rows[:, :-1], effort="xhigh", adaptive=True, inspect=True)
        self.assertEqual(sum(report["stops"].values()), 32)
        self.assertAlmostEqual(report["mean_passes"], used.float().mean().item())
        for depth in (1, 2, 4, 8):
            self.assertEqual(report["stops"][depth], int((used == depth).sum()))
        for key in ("against_dense", "against_draft"):
            expected = report[key]["adaptive"]
            self.assertAlmostEqual(expected["nll"], losses(output, rows[:, 1:]).mean().item(), places=5)
            self.assertEqual(expected["correct"], int((output.argmax(-1) == rows[:, 1:]).sum()))
        for label, effort in (
            ("off", "none"),
            ("mix_1", "low"),
            ("mix_2", "medium"),
            ("mix_4", "high"),
            ("mix_8", "xhigh"),
        ):
            direct = model(rows[:, :-1], effort=effort)
            self.assertAlmostEqual(
                report["against_dense"][label]["nll"], losses(direct, rows[:, 1:]).mean().item(), places=5
            )
