import unittest
from unittest.mock import Mock

import torch

from haru.context_generation import continuations, repeats, summarize


class GenerationTests(unittest.TestCase):
    def test_count_only_later_occurrences_within_the_same_continuation(self):
        self.assertEqual(repeats([1, 2]), (0, 0))
        self.assertEqual(repeats([1, 2] * 4), (3, 5))
        rows = [[1] * 8, [2] * 6, [1, 2, 3]]
        out = summarize(rows, [[2] * 6, [1] * 8, [1, 2, 3]])
        self.assertEqual((out["repeated"], out["total"], out["more"], out["less"]), (6, 8, 1, 1))

    def test_stop_at_first_eos_and_exclude_padding(self):
        model = Mock(
            side_effect=[
                torch.tensor([[9.0, 2.0, 1.0], [9.0, 1.0, 2.0]]),
                torch.tensor([[0.0, 0.0, 2.0], [0.0, 2.0, 0.0]]),
            ]
        )
        actual = continuations(model, torch.tensor([[3], [4]]), "xhigh", 0, 1, 2, prompt_only=True)
        self.assertEqual([call.kwargs["generated"] for call in model.call_args_list], [0, 1])
        self.assertEqual(actual, [[], [2]])
