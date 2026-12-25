import unittest
from unittest.mock import Mock

import torch

from checks.story_copy import practice
from checks.writing_data import practice as writing_examples
from haru.architecture import Config, Decoder
from haru.architecture.story_pointer import StoryPointer
from haru.practice_batches import PracticeBatches
from haru.story_copy import train_pointer
from haru.story_writing import StoryInputs, fit_judge, fit_writer
from haru.v4_data import fit


class PracticeBatchTests(unittest.TestCase):
    def test_last_group_is_weighted_and_only_cached_mode_keeps_features(self):
        for stream in (False, True):
            prepare = Mock(side_effect=sum)
            blocks = PracticeBatches([1, 2, 3], 2, prepare, stream=stream)
            for _ in range(2):
                self.assertEqual(list(blocks), [(3, 2 / 3), (3, 1 / 3)])
            self.assertEqual(prepare.call_count, 4 if stream else 2)
        with self.assertRaises(ValueError):
            PracticeBatches([1], 0, sum, stream=True)

    def test_streamed_training_matches_cached_updates_including_partial_batches(self):
        torch.manual_seed(91)
        tok = fit(["abc"], 258)
        model = Decoder(Config(vocab=258, width=16, ffn=32, layers=4, heads=2, kv_heads=1, context=512))
        inputs = StoryInputs(model.eval().requires_grad_(False), tok, StoryPointer([]))
        stories = list(practice())[:33]
        rows = writing_examples()[:9]

        def trained(stream):
            torch.manual_seed(95)
            reader = train_pointer(tok, stories, 1, latest=True, reduced=True, stream=stream)
            writer, _ = fit_writer(inputs, rows, steps=3, copy_word=True, stream=stream)
            judge, _ = fit_judge(inputs, rows, steps=1, stream=stream)
            return reader, writer, judge

        for a, b in zip(trained(False), trained(True), strict=True):
            for key, param in a.state_dict().items():
                torch.testing.assert_close(param, b.state_dict()[key], atol=2e-5, rtol=1e-4)
