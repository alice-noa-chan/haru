import unittest

import numpy as np
import torch

from haru.architecture import Decoder
from haru.architecture.association import AssociationHead
from haru.architecture.intervention import STATS, Decision, Proposal
from haru.gate_cache import collect
from tests.test_reasoning import small_config


def tiny_reader():
    return Proposal(dict(head=AssociationHead(right=6).state_dict(), table=torch.rand(32, 5), threshold=0.7))


class CacheTests(unittest.TestCase):
    def test_no_label_or_suffix_leakage(self):
        torch.manual_seed(531)
        base = Decoder(small_config())
        reader = tiny_reader()
        rows = np.random.default_rng(1).integers(1, 32, (2, 97))
        observed = collect(base, reader, rows, True)
        for row, pos in [(0, 0), (0, 12), (1, 28), (1, 95)]:
            prefix = rows[row, : pos + 1].tolist()
            isolated = collect(base, reader, [(prefix, [3, 7])])
            i = row * 96 + pos
            torch.testing.assert_close(isolated.features[0], observed.features[i], rtol=2e-5, atol=2e-5)
            other = collect(base, reader, [(prefix, [7, 3])])
            self.assertTrue(torch.equal(other.features, isolated.features))
            self.assertTrue(torch.equal(other.correct, ~isolated.correct))
            self.assertTrue(torch.equal(other.changed, isolated.changed))
        self.assertTrue(torch.isfinite(observed.nll).all())
        self.assertFalse(observed.changed[:, 0].any())
        self.assertEqual(observed.features.size(1), 32 + STATS)
        for inputs in ("stats", "prior", "full"):
            gate = Decision(32, inputs)
            gate.normalize_from(observed.features)
            self.assertTrue(torch.isfinite(gate(observed.features)).all())
