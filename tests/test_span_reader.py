import unittest

import torch

from haru.architecture.links import SpanReader, make_reader
from haru.link_data import Example
from haru.link_train import loss


class SpanTests(unittest.TestCase):
    def test_boundaries(self):
        model = SpanReader(32)
        ids = torch.randint(0, 32, (2, 20))
        for part, full in zip(model(ids[:, :7]), model(ids), strict=True):
            torch.testing.assert_close(part, full[:, :7])
            self.assertTrue(torch.isneginf(part[:, 0, 1:]).all())
            self.assertTrue(torch.isfinite(part[:, :, 0]).all())
        with self.assertRaises(ValueError):
            make_reader(32, "unknown")

    def test_source_detector_trains(self):
        model = make_reader(32, "span")
        examples = [Example([7, 2, 3, 4, 5, 8, 1, 4, 2, 7, 5], [(5, 4)], 2, [8])]
        loss(model, examples, True).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(model.source[-1].weight.grad.abs().sum() > 0)
