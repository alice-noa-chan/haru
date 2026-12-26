import unittest
from dataclasses import replace

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import SOURCES, CandidateDecoder, CandidateHead, context_fields, correction, extract
from tests.test_reasoning import small_config


class CandidateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(712)
        self.base = Decoder(replace(small_config(), layers=11)).eval()
        self.ids = torch.randint(0, 32, (2, 23))

    def test_distance_boundary_and_future_exclusion(self):
        ids = torch.arange(22)[None, :]
        args = (ids, torch.tensor([0]), torch.tensor([17]), torch.tensor([[1, 2, 17, 18]]), torch.ones(1, 22))
        self.assertEqual((context_fields(*args, near=True)[0] > 0).tolist(), [[False, True, True, False]])
        self.assertEqual((context_fields(*args, near=False)[0] > 0).tolist(), [[True, False, False, False]])

    @torch.inference_mode()
    def test_causal_full_sequence_and_sparse_positions(self):
        model = CandidateDecoder(self.base, CandidateHead("combined"))
        model.head.edit[-1].weight.normal_()
        full = model(self.ids, guard=False)
        self.assertFalse(torch.equal(full, self.base(self.ids)))
        torch.testing.assert_close(full[:, :13], model(self.ids[:, :13], guard=False))
        for pos in [(slice(None), -1), (torch.tensor([0, 1, 0]), torch.tensor([1, 6, 17]))]:
            torch.testing.assert_close(full[pos], model(self.ids, positions=pos, guard=False))
        model.head.error[-1].weight.zero_()
        model.head.error[-1].bias.zero_()
        self.assertTrue(torch.equal(model(self.ids), self.base(self.ids)))

    def test_mass_and_control_masks(self):
        _, _, values, fields = extract(self.base, self.ids)
        for source in SOURCES:
            head = CandidateHead(source)
            delta, risk = head(fields)
            self.assertEqual(risk.shape, (46,))
            self.assertTrue((delta == 0).all())
            self.assertEqual(
                int(head.mask.sum()), dict(draft=5, near=9, far=9, split=13, layers=8, combined=16)[source]
            )
        delta = torch.randn_like(values)
        updated = values + correction(values, delta)
        torch.testing.assert_close(updated.exp().sum(1), values.exp().sum(1))
        with self.assertRaises(ValueError):
            CandidateDecoder(self.base, head, parameter_limit=1)
