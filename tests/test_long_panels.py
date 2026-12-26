import unittest

import numpy as np

from haru.aux_transfer import validation_rows
from haru.fresh_eval import panels
from haru.generalization import host_rows, sample_rows
from haru.long_panels import candidates, remove_matches


class PanelTests(unittest.TestCase):
    def test_reserve_new_rows_and_hosts(self):
        def source(n):
            return dict(first_valid_rows=list(range(0, 2 * n, 2)), valid=dict(hosts=n, windows=2 * n))

        ed, june = source(500), source(300)
        new = candidates(8332, ed, june)
        old = panels(8332, ed, june)
        for name, ids in new.items():
            self.assertFalse(set(ids) & set(old[name]))
            self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(len(new["june"]), 44)
        _, early = validation_rows(8332, june)
        self.assertFalse(set(new["june"]) & (set(early) | set(host_rows(june, early))))
        self.assertFalse(set(new["education"]) & set(host_rows(ed)))
        self.assertFalse(set(new["pilot"]) & set(sample_rows(np.arange(1024, 8332))))
        self.assertGreaterEqual(min(new["pilot"]), 1024)

    def test_any_source_can_exclude_a_window(self):
        a = np.arange(20, dtype=np.uint16).reshape(2, 10)
        b = a + 50
        candidates = np.array([a[1] + 1, b[0], a[0] + 100])
        kept = remove_matches([a, b], {"test": candidates}, width=8)
        self.assertEqual(kept["test"].tolist(), [2])
