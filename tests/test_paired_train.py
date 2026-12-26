import copy
import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.teaching import losses
from haru.paired_train import train
from tests.test_reasoning import small_config


class PairedTests(unittest.TestCase):
    def test_matched_training(self):
        torch.manual_seed(21)
        initial = Decoder(small_config())
        batches = torch.randint(0, 32, (4, 2, 9))
        ref = losses(initial(batches[0, :, :-1]), batches[0, :, 1:]).mean().item()
        arms = []
        for focus in (False, True):
            base = copy.deepcopy(initial)
            peer = Peer(base, channels=16)
            log = train(base, peer, batches, 0.001, ref, focus=focus)
            self.assertEqual([row[0] for row in log], [1, 2, 4, 8])
            self.assertEqual(log[0][1], ref)
            self.assertFalse(torch.equal(base.embedding.weight, initial.embedding.weight))
            arms.append(base)
        self.assertFalse(torch.equal(arms[0].embedding.weight, arms[1].embedding.weight))
        with self.assertRaises(ValueError):
            train(base, peer, batches, 0.001, ref + 1, focus=True)
        with self.assertRaises(ValueError):
            train(base, peer, batches[:3], 0.001, ref, focus=True)
