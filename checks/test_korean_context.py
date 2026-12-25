import json
import tempfile
import unittest
from pathlib import Path

from checks.korean_context import prefix
from checks.story_overlap import PromptIndex
from haru.v4_data import fit


class ContextTests(unittest.TestCase):
    def test_prefix_never_crosses_documents_or_reuses_validation_tokens(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample"
            texts = ["ab", "cd", "e<pad>f", "book excerpt", "abcdefgh", "abcdexyz", "other text"]
            rows = [json.dumps(dict(source="textbooks", split="train", text=t)) for t in texts]
            path.write_text("\n".join(rows))
            tokenizer = fit(["z"], 258)
            args = path, "train", tokenizer, 4, PromptIndex({"book"})
            tokens, first = prefix(*args)
            self.assertEqual(first["line"], 5)
            self.assertEqual(tokenizer.decode(tokens), "abcde")
            second, record = prefix(*args, tokens)
            self.assertEqual(record["line"], 7)
            self.assertEqual(tokenizer.decode(second), "other")
            with self.assertRaisesRegex(ValueError, "fills"):
                prefix(path, "train", tokenizer, 80, PromptIndex(set()))
            with self.assertRaisesRegex(ValueError, "split"):
                prefix(path, "val", tokenizer, 4, PromptIndex(set()))
