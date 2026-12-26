import unittest
from types import SimpleNamespace

from haru.answer_cache import request_hash, validate
from haru.cached_eval import CachedLM, outcomes


class CachedEvalTests(unittest.TestCase):
    def setUp(self):
        self.pairs = [([1], [2, 3]), ([4], [5])]
        self.cache = dict(
            model="base", tokenizer="tok", requests=request_hash(self.pairs), scores=[[-3.0, True], [-1.0, False]]
        )

    def test_replay_checks_order_and_runs_once(self):
        lm = SimpleNamespace(used=False, cache=self.cache, model_hash="base", token_hash="tok")
        inputs = [(None, *pair) for pair in self.pairs]
        self.assertEqual(CachedLM._loglikelihood_tokens(lm, inputs), [(-3.0, True), (-1.0, False)])
        with self.assertRaises(ValueError):
            CachedLM._loglikelihood_tokens(lm, inputs)
        with self.assertRaises(ValueError):
            validate(self.cache, "base", "tok", self.pairs[::-1])

    def test_bad_cache(self):
        for change in (
            dict(tokenizer="bad"),
            dict(model="bad"),
            dict(scores=[]),
            dict(scores=[[float("nan"), True], [-1.0, False]]),
            dict(scores=[[-1.0, 0], [-1.0, False]]),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate(dict(self.cache, **change), "base", "tok", self.pairs)

    def test_question_identity_and_order(self):
        sample = dict(doc_id=0, doc_hash="a", prompt_hash="p", target_hash="t", acc_norm=0.0)
        other = dict(sample, doc_id=1, acc_norm=1.0)
        row = outcomes([other, sample])
        self.assertEqual(row["correct"], "01")
        self.assertEqual(row["items"], outcomes([dict(sample, acc_norm=1.0), other])["items"])
        self.assertNotEqual(row["items"], outcomes([dict(sample, target_hash="u"), other])["items"])
        with self.assertRaises(ValueError):
            outcomes([sample, sample])
