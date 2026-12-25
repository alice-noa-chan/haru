import unicodedata
import unittest

import numpy as np

from checks.story_overlap import documents, normalized, scan
from haru.v4_data import fit, padded_rows


class StoryOverlapTests(unittest.TestCase):
    def test_row_boundaries_and_unicode_normalization(self):
        tok = fit(["abc"], 258)
        prompt = "다래는 연못을 바라보았어요."
        text = "앞 문장. " + prompt.replace(" ", "\n  ") + " 뒤 문장."
        rows = np.array(list(padded_rows(tok.encode(text).ids, 8, 1, 0, balance_tails=True)))
        self.assertEqual(list(documents(rows, tok)), [text])
        key = normalized(unicodedata.normalize("NFD", prompt))
        self.assertEqual(scan(documents(rows, tok), {key})["matched_prompts"], 1)
        with self.assertRaisesRegex(ValueError, "EOS"):
            list(documents(rows[:-1], tok))
        rows[1, 0] = 15 if rows[0, -1] != 15 else 16
        with self.assertRaisesRegex(ValueError, "boundary"):
            list(documents(rows, tok))

    def test_never_join_different_documents_or_count_a_repeated_prompt_twice(self):
        report = scan(["abcdefgh", "ijk", "abcdefghijk abcdefghijk"], {"abcdefghijk", "abcdefghijl"})
        self.assertEqual(report, dict(documents=3, affected_documents=1, matched_prompts=1))
