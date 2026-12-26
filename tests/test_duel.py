import unittest
from dataclasses import replace

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateHead, correction
from haru.architecture.duel import Duel, DuelDecoder, compare_pair
from tests.test_reasoning import small_config


class DuelTests(unittest.TestCase):
    def test_pair_preserves_mass_and_replaces_only_the_odds(self):
        torch.manual_seed(72)
        values = torch.randn(6, 32).log_softmax(1)
        wide = correction(values, torch.randn_like(values))
        adjustment = torch.randn(6)
        alone = values[:, :2] + compare_pair(values, adjustment)
        merged = values + compare_pair(values, adjustment, wide)
        torch.testing.assert_close(alone.logsumexp(1), values[:, :2].logsumexp(1))
        torch.testing.assert_close(merged[:, 2:], (values + wide)[:, 2:])
        torch.testing.assert_close(merged[:, :2].logsumexp(1), (values + wide)[:, :2].logsumexp(1))
        torch.testing.assert_close(merged[:, 1] - merged[:, 0], alone[:, 1] - alone[:, 0])
        torch.testing.assert_close(alone[:, 1] - alone[:, 0], values[:, 1] - values[:, 0] + adjustment)

    @torch.no_grad()
    def test_only_visible_prefixes_and_identity_at_initialization(self):
        torch.manual_seed(74)
        base = Decoder(replace(small_config(), layers=11, vocab=65)).eval()
        ids = torch.randint(0, 65, (3, 19))
        duel = Duel("combined")
        torch.testing.assert_close(DuelDecoder(base, duel)(ids), base(ids))
        duel.network[-1].weight.normal_()
        for wide in (None, CandidateHead("combined")):
            model = DuelDecoder(base, duel, wide)
            torch.testing.assert_close(model(ids)[:, 11], model(ids[:, :12], positions=(slice(None), -1)))
        with self.assertRaises(ValueError):
            DuelDecoder(base, duel, parameter_limit=10)
        with self.assertRaises(ValueError):
            Duel("bad")
