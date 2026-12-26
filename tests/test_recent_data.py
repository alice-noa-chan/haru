import tempfile
import unittest
from pathlib import Path

import numpy as np

from haru.recent_data import host_split, prepare, write_windows
from haru.v4_corpus import Filter, PromptIndex
from haru.v4_data import fit


class RecentTests(unittest.TestCase):
    def test_host_boundary_and_original_tokenizer(self):
        hosts = {}
        for i in range(500):
            url = f"https://site{i}.example/news"
            _, split = host_split(url)
            hosts[split] = url
            if len(hosts) == 2:
                break
        self.assertEqual(host_split("https://www.site1.example/a"), host_split("http://SITE1.example/b"))
        tok = fit(["the cat sat on the mat "] * 4, 258)
        rows = [
            dict(
                url=url,
                text=(word + " ") * 600,
                lang="en",
                crawl_date="2026-06-10",
                language_score=0.98,
                quality_score=0.93,
            )
            for url, word in ((hosts["train"], "cat"), (hosts["valid"], "mat"))
        ]
        index = PromptIndex()
        index.add("the question must stay out of this training sample")
        rows += [
            rows[0],
            dict(rows[1], text="the question must stay out of this training sample " + "more words " * 120),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            m = write_windows(rows, tok, Filter(index), p)
            self.assertEqual(m["first_valid_rows"], [0])
            self.assertEqual(m["filter_counts"]["duplicate"], 1)
            self.assertEqual(m["filter_counts"]["prompt_overlap"], 1)
            for split in hosts:
                data = np.fromfile(p / (split + ".bin"), dtype="<u2").reshape(-1, 257)
                self.assertEqual(len(data), m[split]["windows"])
                self.assertEqual(m[split]["hosts"], 1)
                self.assertLess(int(data.max()), 258)
            with self.assertRaises(ValueError):
                prepare(p / "train.bin", p / "valid.bin", p, p / "new")
            self.assertFalse((p / "new").exists())

    def test_reject_missing_hosts(self):
        with self.assertRaises(ValueError):
            host_split("file:///local/document")
