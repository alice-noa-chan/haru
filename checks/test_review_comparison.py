import unittest

import numpy as np
import torch

from checks.haru_family import losses
from checks.review_comparison import depth_losses, select_stories
from haru.architecture import Decoder
from haru.architecture.reasoning import EFFORTS, ReasoningDecoder
from haru.story_continuation import restore_gate
from tests.test_reasoning import small_config


class DepthTests(unittest.TestCase):
    def test_joint_readout_matches_individual_depths_including_channel_gate(self):
        torch.manual_seed(132)
        base = restore_gate(Decoder(small_config()), {"continuation": dict(gate="channel", extra_passes=2)})
        torch.nn.init.normal_(base.blocks[-1].gate_update.project[1].weight)
        review = ReasoningDecoder(base).eval()
        requests = [([2, 3, 4, 5], 2), ([3, 4], 1), ([8, 7, 9, 5, 3], 1)]
        result = depth_losses(review, requests, 2)
        for key in EFFORTS:
            expected = losses(lambda ids: review(ids, effort=key), requests, 2)
            np.testing.assert_allclose(result[key], expected, rtol=1e-5)
        with self.assertRaises(ValueError):
            depth_losses(review.train(), requests)

    def test_sample_without_replacement(self):
        texts = list(range(512))
        indices, sample = select_stories(texts)
        self.assertEqual(sample, indices.tolist())
        self.assertEqual(len(set(sample)), 64)
        self.assertEqual(sample, select_stories(texts)[1])
