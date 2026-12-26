import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.recall import RecallHead, dense_features, last_logits, repeat_features
from tests.test_reasoning import small_config


class RecallTests(unittest.TestCase):
    def test_links_are_directional_and_exclude_future(self):
        ids = torch.tensor([[2, 3, 4, 2, 5, 6]])
        features = repeat_features(ids, torch.tensor([3]))
        self.assertEqual(features[0, 1].sum().item(), 1)
        self.assertEqual(features[0, 0].sum().item(), 0)
        self.assertTrue((repeat_features(ids, torch.tensor([0])) == 0).all())

    def test_causal_budget_and_gradients(self):
        torch.manual_seed(123)
        base = Decoder(small_config()).requires_grad_(False)
        head = RecallHead(32)
        ids = torch.tensor([[1, 2, 3, 1, 6, 7], [5, 8, 7, 6, 4, 9]])
        last = torch.tensor([3, 4])
        hidden = dense_features(base, ids)
        draft = last_logits(base, hidden, last)
        torch.testing.assert_close(draft, base(ids, positions=(torch.arange(2), last)))
        self.assertTrue(torch.equal(draft, head(hidden, ids, last, draft, effort="none")))
        with torch.no_grad():
            head.links.weight.fill_(0.5)
        result = head(hidden, ids, last, draft, effort="high")
        self.assertTrue(((result - draft).sum(-1) <= 8.0).all())
        self.assertEqual(result[0, 6], draft[0, 6])
        for i, k in enumerate(last.tolist()):
            prefix = ids[i : i + 1, : k + 1]
            out = head(dense_features(base, prefix), prefix, last[i : i + 1], draft[i : i + 1], effort="high")
            torch.testing.assert_close(result[i], out[0])
        result.square().mean().backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters()))
