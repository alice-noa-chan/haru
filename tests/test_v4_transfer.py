import unittest
from itertools import islice

from haru.v4_data import fit
from haru.v4_model import Config, Decoder
from haru.v4_relations import encode_pair
from haru.v4_transfer import preference_loss, training_pairs


class TransferTest(unittest.TestCase):
    def test_examples_and_backward(self):
        tok = fit(["test"], 258)
        examples = list(islice(training_pairs(2026), 5))
        self.assertEqual(len(set(e[0] for e in examples)), 5)
        rows = []
        for _, prompts, choices in examples:
            self.assertNotEqual(*prompts)
            self.assertNotEqual(*choices)
            rows.extend(encode_pair(tok, prompts, choices))
        m = Decoder(Config(width=16, heads=2, kv_heads=1, layers=4, vocab=258, ffn=16))
        loss = preference_loss(m, rows, "cpu")
        self.assertTrue(loss.isfinite())
        loss.backward()
        self.assertGreater(m.embedding.weight.grad.abs().sum().item(), 0)
