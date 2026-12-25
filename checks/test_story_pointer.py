import unittest

import torch

from haru.architecture.story_pointer import StoryPointer, copy_distribution
from haru.v4_data import fit


class StoryPointerTests(unittest.TestCase):
    def test_no_question_words_and_distinct_names_with_a_common_prefix(self):
        reader = StoryPointer(["요"])
        tok = fit(["abc"], 258)
        source = reader.sources("이하나가 이하림에게 연필을 줬어요. 민수가 찾는 친구는", tok)
        self.assertIn("이하나", source.names)
        self.assertIn("이하림", source.names)
        self.assertNotIn("민수", source.names)
        self.assertEqual(source.events[source.names.index("이하림"), 0, 3], 1)
        with self.assertRaises(ValueError):
            reader.sources("A. B", tok)

    def test_shared_prefix_copies_end_and_divergence_release_to_decoder(self):
        words = torch.tensor([[3, 4, -1], [3, 4, 5], [3, 6, -1]])
        scores = torch.tensor([2.0, 2.0, 6.0], requires_grad=True)
        logits = torch.zeros(2, 8)
        start = copy_distribution(logits, words, torch.empty(2, 0, dtype=torch.long), scores)
        self.assertGreater(start[0, 3], 0.99)
        probs = copy_distribution(logits, words, torch.tensor([[3, 4], [3, 7]]), scores)
        torch.testing.assert_close(probs.sum(1), torch.ones(2))
        torch.testing.assert_close(probs[1], logits[1].softmax(0))
        self.assertTrue(0.5 < probs[0, 5] < 0.6)
        probs[0, 5].backward()
        self.assertGreater(scores.grad[1], 0)
        self.assertEqual(scores.grad[2], 0)

    def test_padding_cannot_change_the_source_score(self):
        reader = StoryPointer([])
        events = torch.randn(2, 3, 7)
        scored = reader(events, torch.tensor([1, 3]))
        torch.testing.assert_close(scored[:1], reader(events[:1, :1]))
