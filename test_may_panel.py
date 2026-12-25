import unittest

from haru.may_panel import candidates, validate


class MayTests(unittest.TestCase):
    def test_negative_document_offset(self):
        with self.assertRaisesRegex(ValueError, "offset"):
            candidates(None, None, -1)

    def test_only_unseen_evaluation_hosts(self):
        a = dict(
            url="https://www.a.example/page",
            split="eval_only",
            lang="en",
            crawl_date="2026-05-10",
            quality_score=0.93,
            language_score=0.92,
        )
        validate([a], {"b.example"})
        with self.assertRaises(ValueError):
            validate([a], {"a.example"})
        with self.assertRaises(ValueError):
            validate([a, dict(a, url="https://A.example/other")], set())
        for bad in (
            dict(split="train"),
            dict(crawl_date="2026-06-02"),
            dict(language_score=0.5),
            dict(quality_score=1.2),
        ):
            with self.assertRaises(ValueError):
                validate([dict(a, **bad)], set())
