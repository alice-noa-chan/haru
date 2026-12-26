import unittest
from dataclasses import replace

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateDecoder
from haru.candidate_trial import collect, evaluate, fit, gains
from tests.test_reasoning import small_config


class TrialTests(unittest.TestCase):
    def test_sparse_training_and_dense_inference_match(self):
        torch.manual_seed(66)
        base = Decoder(replace(small_config(), layers=11)).eval()
        rows = torch.randint(0, 32, (6, 18))
        data = collect(base, rows)
        self.assertTrue((data.target < 0).any())
        head = fit(data, "combined", epochs=2)
        model = CandidateDecoder(base, head).eval()
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        report = evaluate(head, data, 17)
        with torch.no_grad():
            for name in ("always", "guard"):
                logits = model(rows[:, :-1], guard=name == "guard")
                gold = rows[:, 1:]
                loss = F.cross_entropy(logits.flatten(0, 1), gold.reshape(-1), reduction="none")
                self.assertAlmostEqual(report[name]["nll"], loss.double().mean().item(), places=5)
                self.assertEqual(report[name]["correct"], int((logits.argmax(-1) == gold).sum()))
                if name == "always":
                    change = gains(data, head(data.fields)[0])
                    torch.testing.assert_close(data.old_loss - change, loss)
                    self.assertTrue((change[data.target < 0] == 0).all())

    def test_labels_do_not_leak_into_features(self):
        torch.manual_seed(52)
        base = Decoder(replace(small_config(), layers=11)).eval()
        rows = torch.tensor([[4, 2, 4, 1], [7, 7, 9, 7]])
        first = collect(base, rows)
        self.assertEqual(first.seen.tolist(), [False, True, False, True, False, True])
        rows[:, -1] += 1
        other = collect(base, rows)
        self.assertTrue(torch.equal(first.fields, other.fields))
        self.assertTrue(torch.equal(first.values, other.values))
