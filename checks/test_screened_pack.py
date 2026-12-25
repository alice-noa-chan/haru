import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from checks.screened_pack import copy_split


class PackTests(unittest.TestCase):
    def test_small_haru_rejects_large_token_ids(self):
        with TemporaryDirectory() as temp:
            rows = np.array([[8192, 1, 0]], dtype="<u2")
            with self.assertRaisesRegex(ValueError, "Bad token"):
                copy_split(rows, Path(temp) / "bad", dict(documents=1, excluded=[]), vocab=8192)

    def test_exclusions_follow_whole_documents_even_across_blocks(self):
        rows = np.array([[2, 1, 0]] * 4095 + [[3, 4, 5], [5, 1, 0], [6, 7, 1]], dtype="<u2")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "out"
            info = copy_split(rows, path, dict(documents=4097, excluded=[4095]))
            self.assertEqual(info, dict(documents=4096, windows=4096, tokens=4097))
            self.assertEqual(np.fromfile(path, dtype="<u2")[-3:].tolist(), [6, 7, 1])

    def test_never_cut_a_long_document_or_keep_interior_padding(self):
        with TemporaryDirectory() as temp:
            rows = np.array([[2, 3, 4], [4, 1, 0], [6, 1, 0]], dtype="<u2")
            meta = dict(documents=2, excluded=[])
            info = copy_split(rows, Path(temp) / "out", meta, 1)
            self.assertEqual(info["windows"], 2)
            rows[0, 1] = 0
            with self.assertRaises(ValueError):
                copy_split(rows, Path(temp) / "bad", meta)
