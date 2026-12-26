import unittest

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.vocabulary import JointReview, states
from tests.test_reasoning import small_config


class JointReviewTests(unittest.TestCase):
    def test_paired_outputs_and_gradients(self):
        for source in ("middle", "last"):
            model = JointReview(Decoder(small_config()), source)
            ids = torch.randint(32, (2, 9))
            draft, active = model(ids, compare=True)
            self.assertTrue(torch.equal(draft, active))
            self.assertTrue(torch.equal(draft, model.base(ids)))
            active.square().mean().backward()
            for p in (model.base.blocks[0].out.weight, model.base.blocks[-1].out.weight, model.reader.edit[-1].weight):
                self.assertGreater(float(p.grad.abs().sum()), 0)
            with torch.no_grad():
                model.reader.edit[-1].weight.normal_()
                final, mid = states(model.base, ids)
                raw = model.reader(final, mid if source == "middle" else final, model.base.embedding.weight)
                draft, active = model(ids, compare=True)
                torch.testing.assert_close(active, torch.lerp(draft, raw, 0.25))
                self.assertFalse(torch.equal(draft, active))
                torch.testing.assert_close(draft, F.linear(final, model.base.embedding.weight))
                pos = (torch.arange(2), torch.tensor([3, 6]))
                selected = model(ids, positions=pos)
                torch.testing.assert_close(selected, active[pos])
                torch.testing.assert_close(selected[0], model(ids[:1, :4])[0, -1])

    def test_guards(self):
        base = Decoder(small_config())
        with self.assertRaises(ValueError):
            JointReview(base, "unknown")
        with self.assertRaises(ValueError):
            JointReview(base, "last", parameter_limit=1)
