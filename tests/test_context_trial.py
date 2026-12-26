import unittest

import torch

from haru.architecture import Decoder
from haru.context_trial import BLIND, cases
from haru.gate_cache import collect
from tests.test_gate_cache import tiny_reader
from tests.test_reasoning import small_config


class ContextTests(unittest.TestCase):
    def test_matched_data_is_separate(self):
        data = cases()
        prompts = {row.prompt for name in BLIND for row in data[name]}
        self.assertEqual(len(prompts), 576)
        for name in ("fit", "calibrate"):
            replacement = data[name + "_matched"]
            self.assertEqual(len(replacement), len(data[name]))
            self.assertFalse(prompts.intersection(row.prompt for row in replacement))
            for i in range(0, 640 if name == "fit" else 192, 2):
                first, second = replacement[i : i + 2]
                self.assertEqual(first.answer, second.alternative)
                self.assertNotEqual(first.prompt, second.prompt)
        for keep, swap in zip(data["keep"], data["exchange"], strict=True):
            self.assertEqual(keep.answer, swap.alternative)

    def test_context_does_not_use_padding(self):
        base = Decoder(small_config())
        reader = tiny_reader()
        rows = [([2, 4, 1], [3, 5]), ([3, 2, 5, 1, 7, 8], [1, 6])]
        simple = collect(base, reader, rows)
        full = collect(base, reader, rows, with_context=True)
        single = collect(base, reader, rows[:1], with_context=True)
        torch.testing.assert_close(simple.features, full.features[:, : simple.features.size(1)])
        torch.testing.assert_close(single.features[0], full.features[0])
