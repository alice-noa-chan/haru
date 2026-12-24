import tempfile
import unittest
from pathlib import Path

import numpy as np

from haru.extra_data import write_split


class ExtraDataTests(unittest.TestCase):
    def test_exact_once_deterministic_and_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            data = np.repeat(np.arange(1, 1034, dtype="<u2")[:, None], 257, axis=1)
            sources = (data[:920], data[920:])
            seen = set()
            record = write_split(p / "one", sources, seen, 2048, 671)
            self.assertEqual(record["source_windows"], dict(education=920, june=113))
            self.assertEqual(len(seen), len(data))
            write_split(p / "two", sources, set(), 2048, 671)
            self.assertEqual((p / "one").read_bytes(), (p / "two").read_bytes())
            out = np.fromfile(p / "one", dtype="<u2").reshape(-1, 257)
            np.testing.assert_array_equal(out[np.argsort(out[:, 0])], data)
            with self.assertRaises(ValueError):
                write_split(p / "overlap", sources, seen, 2048, 672)
            with self.assertRaises(ValueError):
                write_split(p / "invalid", sources, set(), 100, 672)
            with self.assertRaises(FileExistsError):
                write_split(p / "one", sources, set(), 2048, 672)
