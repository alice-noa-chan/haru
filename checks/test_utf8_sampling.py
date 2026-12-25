import unittest

import torch

from haru.architecture import Config, Decoder
from haru.story_ideas import propose
from haru.utf8_sampling import byte_map, transition, utf8_table
from haru.v4_data import fit


class Utf8Sampling(unittest.TestCase):
    def test_korean_and_four_byte_characters_can_span_tokens(self):
        tok = fit(["abc"], 258)
        table = utf8_table(tok)
        for text in ("가희", "🚀", "á", "한글 and English", "힣", "€"):
            state = 0
            for token in tok.encode(text).ids:
                state = int(table[state, token])
                self.assertGreaterEqual(state, 0)
            self.assertEqual(state, 0)
        self.assertEqual(len(byte_map()), 256)

    def test_invalid_continuations_and_special_ranges(self):
        for lead, tail in [
            (b"", b"\x80"),
            (b"\xe0", b"\x80"),
            (b"\xed", b"\xa0"),
            (b"\xf0", b"\x80"),
            (b"\xf4", b"\x90"),
            (b"\xc2", b"x"),
        ]:
            self.assertEqual(transition(lead, tail), -1)
        self.assertEqual(transition(b"\xea", b"\xb0\x80\xeb"), 2)

    def test_no_partial_character_at_budget_or_eos(self):
        torch.manual_seed(56)
        model = Decoder(Config(vocab=258, width=16, ffn=32, heads=2, kv_heads=1, layers=4, context=32)).eval()
        tok = fit(["abc"], 258)
        table = utf8_table(tok)
        for steps in (1, 2, 3, 9):
            endings = propose(model, [4], 0, 1, attempts=32, steps=steps, seed=19, transitions=table)
            for row in endings:
                raw = bytes(byte_map()[tok.id_to_token(i)] for i in row)
                self.assertEqual(raw.decode("utf8"), tok.decode(row))
