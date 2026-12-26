import unittest

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.peer_blend import STRENGTHS
from haru.architecture.peer_gate import PeerDecoder, PeerGate
from haru.blend_data import collect
from tests.test_reasoning import small_config


class BlendDataTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(38)
        base = Decoder(small_config())
        self.model = PeerDecoder(base, Peer(base, channels=16), PeerGate()).eval()
        self.rows = torch.randint(0, 32, (5, 9))

    @torch.inference_mode()
    def test_gate_replay_and_loss_identity(self):
        data = collect(self.model, self.rows)
        scores = self.model(self.rows[:, :-1], effort="medium")
        loss = F.cross_entropy(scores.transpose(1, 2), self.rows[:, 1:], reduction="none")
        old = data["gate"].unsqueeze(-1)
        torch.testing.assert_close(data["loss"].gather(-1, old).squeeze(-1), loss)
        torch.testing.assert_close(data["top"].gather(-1, old).squeeze(-1), scores.argmax(-1))
        losses = data["loss"]
        estimate = torch.lerp(losses[..., :1], losses[..., -1:], torch.tensor(STRENGTHS)) + data["curvature"]
        torch.testing.assert_close(estimate, losses)

    def test_next_token_only_changes_labels(self):
        before = collect(self.model, self.rows)
        self.rows[:, -1] = (self.rows[:, -1] + 1) % 32
        after = collect(self.model, self.rows)
        for key in ("stats", "edits", "curvature", "top", "gate"):
            torch.testing.assert_close(before[key], after[key])
