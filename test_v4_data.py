import unittest

from haru.v4_data import fit, split_documents, windows


class CorpusTest(unittest.TestCase):
    def test_split(self):
        a, b = split_documents([["Example text", " EXAMPLE  text "], ["other", "", "ignored"]], 2)
        self.assertCountEqual(a + b, ["Example text", "other"])
        self.assertEqual((a, b), split_documents([["Example text", "other"]], 2))

    def test_windows(self):
        tok = fit(["abc1234", "def"], 258)
        self.assertEqual(tok.decode(tok.encode("Hi 3!").ids), "Hi 3!")
        rows = list(windows(tok, ["abc", "def"], 3))
        self.assertEqual([tok.decode(row) for row in rows], ["abc", "def"])
        self.assertTrue(all(row[-1] == 1 for row in rows))
