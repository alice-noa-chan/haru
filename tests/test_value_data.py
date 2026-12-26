import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from haru.candidate_trial import Examples
from haru.mix_trial import checksum
from haru.reasoning_io import digest
from haru.value_data import indices, load_examples


class ValueDataTests(unittest.TestCase):
    def test_disjoint_windows_and_source_check(self):
        order = np.random.default_rng(22).permutation(8000)
        identity = dict(seed=22, updates=4, batch=32, order=checksum(order[:128]))
        valid = np.random.default_rng(671).permutation(8000)
        source = dict(train=checksum(order[128:][6400:6656]), validation=checksum(valid[6400:6528]))
        splits = indices(identity, 8000, 8000, source)
        self.assertEqual(len(set(splits["fit"]) - set(order[: 128 + 6656])), 512)
        checked = set(splits["first"]) | set(splits["repeat"])
        self.assertEqual(len(checked - set(valid[:6784])), 256)
        with self.assertRaises(ValueError):
            indices(identity, 8000, 8000, dict(source, train="wrong"))

    def test_verified_tensor_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "fit.pt"
            examples = Examples(*[torch.zeros(3) for _ in range(5)])
            torch.save(dict(rows="ok", examples=examples._asdict()), path)
            record = dict(rows="ok", sha256=digest(path))
            self.assertEqual(len(load_examples(root, "fit", record).target), 3)
            with self.assertRaises(ValueError):
                load_examples(root, "fit", dict(record, rows="wrong"))
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_examples(root, "fit", record)
