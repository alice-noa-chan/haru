import unittest

import torch

from haru.architecture import Decoder
from haru.vocab_trial import VocabReview, extract, fit_reader, measure, propose, states
from tests.test_reasoning import small_config


class VocabTests(unittest.TestCase):
    def test_identity_at_init_then_frozen_training(self):
        base = Decoder(small_config()).requires_grad_(False)
        rows = torch.randint(0, 32, (4, 97))
        data = extract(base, rows.numpy())
        heads = {}
        for source in ("middle", "last"):
            head = VocabReview(32)
            torch.testing.assert_close(head(data[0], data[1], base.embedding.weight), base(rows[:, :-1]))
            heads[source] = fit_reader(base, data, source)
        results, absent = measure(base, heads, data)
        self.assertTrue(all(p.grad is None for p in base.parameters()))
        self.assertTrue(torch.equal(results["middle"].nll[:, 0], results["last"].nll[:, 0]))
        self.assertEqual(bool(absent[0]), rows[0, 0] != rows[0, 1])
        hidden, mid = states(base, rows[:1, :9])
        feats, _ = propose(
            heads["middle"],
            hidden[:, -1],
            mid[:, -1],
            base.embedding.weight,
            rows[:1, :9],
            torch.tensor([8]),
            base(rows[:1, :9])[:, -1],
        )
        torch.testing.assert_close(feats[0], results["middle"].features[8], atol=2e-5, rtol=2e-5)
