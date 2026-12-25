import unittest

import numpy as np
from tokenizers import Tokenizer, models

from checks.joint_vocabulary import reconstruct, select


class JointTests(unittest.TestCase):
    def test_restore_overlap_once_and_do_not_join_documents(self):
        tok = Tokenizer(models.WordLevel({"A": 2, "B": 3, "C": 4, "D": 5, "<pad>": 0, "<eos>": 1}))
        rows = np.array([[2, 3, 4], [4, 1, 0], [5, 1, 0]])
        self.assertEqual(list(reconstruct(rows, tok)), ["A B C", "D"])
        with self.assertRaises(ValueError):
            list(reconstruct(rows[:1], tok))
        with self.assertRaises(ValueError):
            list(reconstruct(rows[[0, 2]], tok))

    def test_validation_has_priority_over_normalized_training_duplicates(self):
        seen = set()
        valid = "하루가 그림을 그렸어요. " * 4
        train = "맑은 하늘 아래서 같이 놀아요. " * 4
        select([valid], seen, 10)
        self.assertEqual(select([valid.replace(" ", ""), train], seen, 10), [train.strip()])
