import unittest
from unittest.mock import patch

import torch

from haru.architecture import Decoder
from haru.architecture.vocabulary import JointReview
from haru.review_schedule import POLICIES, strength
from tests.test_reasoning import small_config


class ScheduleTests(unittest.TestCase):
    def test_matched_exposure(self):
        rows = {p: [strength(p, i, 128) for i in range(128)] for p in POLICIES}
        for p in ("linear", "cosine", "early", "late", "weak"):
            self.assertAlmostEqual(sum(rows[p]), 16)
        for p in ("linear", "cosine", "early"):
            self.assertEqual(rows[p][0], 0.25)
            self.assertEqual(rows[p][-1], 0)
            self.assertEqual(rows[p], sorted(rows[p], reverse=True))
        self.assertEqual(rows["late"], rows["early"][::-1])
        for args in (("unknown", 0, 2), ("linear", 0, 1), ("dense", 2, 2)):
            with self.assertRaises(ValueError):
                strength(*args)

    def test_skip_and_detach(self):
        m = JointReview(Decoder(small_config()), "middle")
        x = torch.randint(32, (2, 9))
        with patch.object(m.reader, "correction", side_effect=AssertionError):
            draft, active = m(x, compare=True, strength=0)
            self.assertTrue(torch.equal(draft, m.base(x)) and torch.equal(active, draft))
        with self.assertRaises(ValueError):
            m(x, strength=float("nan"))
        with torch.no_grad():
            m.reader.edit[-1].weight.normal_()
        a = m(x)
        a.sum().backward()
        grad = m.base.blocks[0].out.weight.grad.clone()
        m.zero_grad(set_to_none=True)
        b = m(x, detach_source=True)
        b.sum().backward()
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(grad, m.base.blocks[0].out.weight.grad))
        self.assertGreater(m.reader.edit[-1].weight.grad.abs().sum().item(), 0)
