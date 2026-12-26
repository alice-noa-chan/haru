import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.peer import Peer
from haru.architecture.peer_gate import PeerDecoder, PeerGate
from haru.architecture.peer_route import FEATURES, DepthRouter
from haru.architecture.reasoning import EFFORTS
from haru.route_data import collect, options
from tests.test_reasoning import small_config


class RouteDataTests(unittest.TestCase):
    def test_command_paths(self):
        args = options("Collect").parse_args("--base b --data d --peer p --education e --recent r --output o".split())
        self.assertEqual(args.peer.name, "p")
        self.assertEqual(args.output.name, "o")

    def test_causal_features_and_fixed_depth_outcomes(self):
        torch.manual_seed(19)
        base = Decoder(small_config())
        model = PeerDecoder(base, Peer(base, channels=16), PeerGate()).eval()
        rows = torch.randint(0, 32, (5, 11))
        trace = collect(model, rows)
        for i, name in enumerate(EFFORTS):
            logits = model(rows[:, :-1], effort=name)
            torch.testing.assert_close(logits.argmax(-1), trace["top"][..., i])
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), rows[:, 1:], reduction="none")
            torch.testing.assert_close(loss, trace["loss"][..., i])
        rows[:, 6:] = (rows[:, 6:] + 1) % 32
        other = collect(model, rows)
        torch.testing.assert_close(trace["x"][:, :6], other["x"][:, :6])
        self.assertEqual(trace["x"].shape, (5, 10, FEATURES))

    def test_ceiling_cost_and_ties(self):
        router = DepthRouter()
        x = torch.zeros((3, FEATURES))
        with torch.no_grad():
            router.gains.bias.copy_(torch.tensor([0.0, 0.0, 0.0, 0.0]))
            self.assertEqual(router(x, "xhigh", cost=0.0).sum(), 0)
            router.gains.bias.copy_(torch.tensor([0.0001, 0.001, 0.002, 0.003]))
            self.assertEqual(router(x, "none").tolist(), [0] * 3)
            self.assertEqual(router(x, "low").tolist(), [0] * 3)
            self.assertEqual(router(x, "medium").tolist(), [2] * 3)
            self.assertEqual(router(x, "xhigh").tolist(), [4] * 3)
