import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.peer_gate import PeerDecoder, PeerGate
from haru.peer_public import fixed_pair, score_batch
from tests.test_reasoning import small_config


class PublicTests(unittest.TestCase):
    @torch.inference_mode()
    def test_unpadded_generation_and_batched_scores_agree(self):
        torch.manual_seed(19)
        base = Decoder(small_config())
        peer = Peer(base, channels=12)
        model = PeerDecoder(base, peer, PeerGate()).eval()
        rows = [([2, 5, 3, 1], 2), ([9, 5, 1, 3, 2, 3], 3)]
        results, n = score_batch(model, peer, rows)
        pair, count = fixed_pair(model, rows)
        self.assertEqual(n, count)
        self.assertEqual(set(pair), {"dense", "mix_2"})
        for key, values in pair.items():
            torch.testing.assert_close(values, results[key])
        self.assertEqual(n, 5)
        for i, (ids, boundary) in enumerate(rows):
            for name, effort in (("dense", "none"), ("gate_1", "low"), ("gate_2", "medium"), ("signed_2", "medium")):
                total = 0
                for pos in range(boundary, len(ids)):
                    logit = model(
                        torch.tensor([ids[:pos]]), positions=(slice(None), -1), effort=effort, signed=name == "signed_2"
                    )
                    total += logit.log_softmax(-1)[0, ids[pos]].item()
                self.assertAlmostEqual(results[name][0][i].item(), total, places=5)
