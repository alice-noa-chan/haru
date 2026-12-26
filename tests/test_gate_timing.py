import unittest
from unittest.mock import patch

import torch

from haru.architecture import Decoder
from haru.architecture.intervention import Decision
from haru.gate_cache import collect
from haru.gate_timing import decide
from haru.gate_trial import choose, scores, selected
from tests.test_gate_cache import tiny_reader
from tests.test_reasoning import small_config


class LiveTests(unittest.TestCase):
    @torch.no_grad()
    def test_live_logits_match_replayed_actions(self):
        ids = torch.randint(0, 32, (8, 12))
        reader = tiny_reader()
        base = Decoder(small_config())
        for inputs, extra, outputs in [("prior", False, 1), ("full", False, 1), ("full", False, 4), ("full", True, 1)]:
            gate = Decision(64 if extra else 32, inputs, outputs)
            examples = collect(base, reader, [(row.tolist(), [9, 12]) for row in ids], with_context=extra)
            choices = choose(scores(gate(examples.features)), 0.5)
            live = decide(base, reader, ids, (gate, 0.5, extra))
            torch.testing.assert_close(-live.log_softmax(1)[:, 9], selected(examples.nll, choices))
        with patch.object(reader.reader, "forward", side_effect=AssertionError):
            output = decide(base, reader, ids, (Decision(32, "prior"), 1.0, False))
        torch.testing.assert_close(output, base(ids, positions=(slice(None), -1)))
