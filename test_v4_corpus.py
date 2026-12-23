import unittest

from haru.v4_corpus import Filter, PromptIndex, words


class Corpus(unittest.TestCase):
    def test_contiguous_match(self):
        index = PromptIndex()
        index.add("Where did Jane leave her small book last Saturday?")
        index.add("How do magnets work?")
        self.assertTrue(index.matches(words("Someone asked, HOW do magnets work!")))
        self.assertTrue(index.matches(words("Did Jane leave her small book last Saturday?")))
        self.assertFalse(index.matches(words("Where did Jane leave her other book last Saturday?")))

    def test_filter_before_split(self):
        index = PromptIndex()
        index.add("What makes a planet round?")
        guard = Filter(index)
        text = " ".join(f"word{i}" for i in range(90))
        self.assertIsNone(guard.accept(text + " What makes a planet round?"))
        self.assertIsNotNone(guard.accept(text))
        self.assertIsNone(guard.accept(text.upper()))
        self.assertIsNone(guard.accept(text.replace("word45", "insert")))
        self.assertEqual(guard.stats["prompt_overlap"], 1)
        self.assertEqual(guard.stats["duplicate"], 1)
        self.assertEqual(guard.stats["similar"], 1)
