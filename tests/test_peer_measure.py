import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.peer_gate import PeerDecoder, PeerGate
from haru.peer_measure import evaluate_batch, measure
from tests.test_reasoning import small_config


class MeasureTests(unittest.TestCase):
    @torch.inference_mode()
    def test_matches_decoder_at_every_depth(self):
        torch.manual_seed(394)
        base = Decoder(small_config()).eval()
        peer = Peer(base, channels=8)
        model = PeerDecoder(base, peer, PeerGate()).eval()
        ids = torch.randint(0, 32, (2, 11))
        pos = (torch.tensor([0, 0, 1]), torch.tensor([0, 7, 9]))
        target = torch.tensor([4, 7, 3])
        out = evaluate_batch(model, peer, ids, pos, target)
        for depth, effort in [(1, "low"), (2, "medium"), (4, "high"), (8, "xhigh")]:
            for mode in ("gate", "signed"):
                scores = model(ids, positions=pos, effort=effort, signed=mode == "signed")
                row = out[f"{mode}_{depth}"]
                torch.testing.assert_close(row.loss, -scores.log_softmax(-1)[torch.arange(3), target])
                self.assertTrue(torch.equal(row.top, scores.argmax(-1)))

    def test_no_future_in_prefix_counts(self):
        base = Decoder(small_config()).eval()
        peer = Peer(base, channels=8)
        model = PeerDecoder(base, peer, PeerGate()).eval()
        result = measure(model, peer, torch.tensor([[1, 2, 1, 3], [4, 4, 2, 2], [4, 5, 6, 7]]))
        for row in result.values():
            self.assertEqual(row["available"]["count"], 3)
            self.assertEqual(row["absent"]["count"], 6)
            self.assertEqual(row["correct"] - result["dense"]["correct"], row["fixes"] - row["lost"])
