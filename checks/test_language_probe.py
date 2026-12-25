import unittest

from tokenizers import Tokenizer, models

from checks.language_probe import TRIPLES, probe


class LanguageTests(unittest.TestCase):
    def test_round_trip_detects_unknowns_even_when_short(self):
        tokenizer = Tokenizer(models.WordLevel({"하루": 0, "<unk>": 1}, unk_token="<unk>"))
        result = probe(tokenizer, ["하루", "晴れ"])
        self.assertEqual(result["tokens"], 2)
        self.assertEqual(result["exact"], 1)
        self.assertTrue(all(len(set(row)) == 3 for row in TRIPLES))
