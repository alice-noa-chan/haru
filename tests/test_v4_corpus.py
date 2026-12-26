import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from checks.pilot_data import scan
from haru.v4_corpus import Filter, PromptIndex, prepare, words, write_windows
from haru.v4_data import fit
from haru.v4_utilization import measure


class Corpus(unittest.TestCase):
    def test_short_document_and_last_target_survive_the_write_buffer(self):
        texts = ["abc", "a" * 4101, "efgh"]
        tok = fit(texts, 258)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.bin"
            with path.open("wb") as stream:
                size, targets = write_windows(stream, tok, texts, 4, True)
            rows = np.fromfile(path, dtype="<u2").reshape(-1, 5)
            self.assertEqual(size, len(rows))
            self.assertEqual(targets, sum(map(len, texts)))
            stats = scan(rows, 258, 0, 1, validation=False, index={}, balance_tails=True)
            self.assertEqual(stats["eos"], 3)
            self.assertEqual(stats["targets"], targets)

    def test_replay_uses_real_target_counts_for_both_formats(self):
        samples = [(0, "train", "abc"), (0, "train", "abcdefghij"), (0, "valid", "hello")]

        def accepted(paths, guard, limit):
            for row in samples:
                guard.stats["accepted"] += 1
                yield row

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(PromptIndex, "load", return_value=PromptIndex()),
            patch("haru.v4_corpus.accepted_documents", accepted),
            patch("haru.v4_utilization.accepted_documents", accepted),
        ):
            paths = [Path("sample.jsonl")]
            for keep, expected in [(False, 8), (True, 13)]:
                root = Path(directory) / str(keep)
                meta = prepare(paths, None, root, 10, 100, 4, 258, keep_endings=keep)
                self.assertEqual(meta["train"]["tokens"], expected)
                self.assertEqual(meta["source_tokens"]["sample.jsonl/train"], expected)
                self.assertEqual("pad_id" in meta, keep)
                replay = measure(paths, root, None)
                self.assertEqual(replay["sources"]["sample.jsonl/train"][4]["possible_targets"], 13)

    def test_contiguous_match(self):
        index = PromptIndex()
        index.add("Where did Jane leave her small book last Saturday?")
        index.add("How do magnets work?")
        self.assertTrue(index.matches(words("Someone asked, HOW do magnets work!")))
        self.assertTrue(index.matches(words("Did Jane leave her small book last Saturday?")))
        self.assertFalse(index.matches(words("Where did Jane leave her other book last Saturday?")))

    def test_replay_stops_at_the_last_written_batch(self):
        def accepted(paths, guard, limit):
            for i in range(600):
                guard.stats["accepted"] += 1
                yield 0, "valid" if i == 0 else "train", "hello"

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(PromptIndex, "load", return_value=PromptIndex()),
            patch("haru.v4_corpus.accepted_documents", accepted),
            patch("haru.v4_utilization.accepted_documents", accepted),
        ):
            paths = [Path("first.jsonl"), Path("empty.jsonl")]
            root = Path(directory) / "early"
            meta = prepare(paths, None, root, 600, 1, 4, 258, keep_endings=True)
            self.assertEqual(meta["filter_counts"]["accepted"], 600)
            self.assertEqual(meta["train"]["documents"], 511)
            replay = measure(paths, root, None)
            self.assertEqual(replay["sources"]["first.jsonl/train"][4]["possible_targets"], 511 * 5)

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
