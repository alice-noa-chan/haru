import unittest

import torch

from haru.architecture.peer_blend import STRENGTHS, PeerBlend, candidates
from haru.blend_fit import fit


class BlendFitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.draft = torch.randn(3, 64, 10)
        self.advice = torch.randn_like(self.draft)
        self.features, log_z = candidates(self.draft, self.advice)
        gold = self.advice.argmax(-1, keepdim=True)
        loss = log_z - torch.lerp(self.draft.gather(-1, gold), self.advice.gather(-1, gold), torch.tensor(STRENGTHS))
        self.data = dict(**self.features, gold=gold.squeeze(-1), loss=loss)

    def test_learn_and_apply_without_targets(self):
        model = fit(self.data)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 44)
        self.assertTrue((model.select(**self.features) > 0).any())
        for policy in ("free", "balanced", "protected", "locked"):
            idx = model.select(**self.features, policy=policy)
            expected = self.features["top"].gather(-1, idx.unsqueeze(-1)).squeeze(-1)
            actual = model(self.draft, self.advice, policy=policy)
            torch.testing.assert_close(actual.argmax(-1), expected)
            if policy == "locked":
                torch.testing.assert_close(expected, self.draft.argmax(-1))

    @torch.no_grad()
    def test_protection_can_veto_a_balanced_switch(self):
        model = PeerBlend()
        for param in model.parameters():
            param.zero_()
        model.gain.linear.bias.fill_(10)
        model.switch.linear.bias.copy_(torch.tensor([0.22, 0.20]))
        draft = torch.tensor([[2.0, 1.0]])
        advice = draft.flip(-1)
        self.assertEqual(int(model(draft, advice, policy="balanced").argmax()), 1)
        self.assertEqual(int(model(draft, advice).argmax()), 0)
        identical, _ = candidates(draft, draft)
        self.assertEqual(int(model.select(**identical)), 0)

    def test_no_observed_switches(self):
        self.data["top"].zero_()
        with self.assertRaises(ValueError):
            fit(self.data)
