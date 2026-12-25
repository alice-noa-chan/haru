import unittest

import torch

from haru.architecture.story_memory import StoryMemory, observations, parts, vocabulary


class MemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(53)
        self.prompt = "가희가 가방을 메었어요. 준호에게 가방을 줬어요. 가방의 주인은"
        self.choices = ["가희예요.", "준호예요."]
        self.memory = StoryMemory(vocabulary([self.prompt]))

    def test_query_is_not_evidence_and_new_characters_do_not_grow_the_model(self):
        row = observations(self.prompt, {"준호"}, {})
        self.assertEqual(row.tolist(), [[1, 0, 0, 0], [1, 1, 1, 0]])
        self.assertNotIn("주", self.memory.alphabet)
        with self.assertRaises(ValueError):
            parts("No story here")
        with self.assertRaises(ValueError):
            self.memory.prepare([(self.prompt, self.choices[:1])])

    def test_initially_neutral_then_learns_from_both_sentences(self):
        batch = self.memory.prepare([(self.prompt, self.choices)])
        delta = self.memory(*batch)
        self.assertEqual(delta.abs().sum().item(), 0)
        (-delta[0, 1]).backward()
        self.assertGreater(self.memory.read.weight.grad.norm().item(), 0)

    def test_shared_object_does_not_count_as_a_color_match(self):
        prompt = "가희는 빨간 가방을 샀어요. 준호는 파란 가방을 샀어요. 가희의 가방은"
        features, _ = self.memory.prepare([(prompt, ["빨간 가방이에요.", "파란 가방이에요."])])
        torch.testing.assert_close(features[:, :, 1], torch.eye(2))

    def test_order_padding_abstention_and_no_links(self):
        torch.nn.init.normal_(self.memory.read.weight)
        a = (self.prompt, self.choices)
        b = ("하늘이 맑아요. " + self.prompt, self.choices)
        batch = self.memory.prepare([a, b, (self.prompt, self.choices[::-1]), (self.prompt, ["가희", "세영"])])
        scores = self.memory(*batch)
        torch.testing.assert_close(scores[0], self.memory(*self.memory.prepare([a]))[0])
        torch.testing.assert_close(scores[0], scores[2].flip(0))
        self.assertEqual(scores[3].abs().sum().item(), 0)
        self.assertEqual(self.memory(*batch, links=False).abs().sum().item(), 0)
