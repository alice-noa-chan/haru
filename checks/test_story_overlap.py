import unicodedata
import unittest

import numpy as np

from checks.purpose_cases import held_out
from checks.story_overlap import PromptIndex, documents, evaluation_prompts, normalized, scan
from checks.writing_transfer import open_requests
from haru.v4_data import fit, padded_rows


class StoryOverlapTests(unittest.TestCase):
    def test_filter_keeps_exact_overlaps_short_prompts_and_special_characters(self):
        prompts = {"[", "]-", "^", "a", "aba", "ba", "가나다라마바사아", "가나다라마바사아자", "가나다라마바사아차"}
        index = PromptIndex(prompts)
        for doc in ("", "ababa", "[]-^ab", "가나다라마바사아자", "가나다라마바사아차abc", "가나다라마바사아"):
            self.assertEqual(index.matches(doc), {p for p in prompts if p in doc})
        self.assertFalse(PromptIndex(set()).matches("anything"))
        with self.assertRaisesRegex(ValueError, "Empty"):
            PromptIndex([""])

    def test_audit_includes_open_and_paired_requests(self):
        prompts = set(evaluation_prompts())
        requests = open_requests() + [case.request for _, pair in held_out() for case in pair]
        self.assertEqual(len({r.prompt for r in requests}), 37)
        self.assertTrue(all(r.prompt in prompts for r in requests))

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
