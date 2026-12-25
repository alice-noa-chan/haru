import tempfile
import unittest
from pathlib import Path

import torch

from checks.story_memory import check_splits, examples, fit, questions
from haru.architecture import Config, Decoder
from haru.architecture.story_memory import StoryMemory, observations, parts, vocabulary
from haru.story_reader import load_reader, rank
from haru.v4_data import fit as fit_tokenizer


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

    def test_reader_round_trip_and_binding(self):
        tok = fit_tokenizer(["abc"], 258)
        model = Decoder(Config(vocab=258, width=16, ffn=32, heads=2, kv_heads=1, layers=4, context=512)).eval()
        items = questions(list(examples(False))[:2])
        reader = StoryMemory(vocabulary(p for p, _ in items))
        fit(reader, reader.prepare(items), torch.zeros(4, 2))
        scores = rank(model, tok, reader, items)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "reader.pt"
            torch.save(dict(binding={"id": 1}, symbols=list(reader.alphabet), reader=reader.state_dict()), path)
            loaded = load_reader(path, {"id": 1})
            torch.testing.assert_close(scores, rank(model, tok, loaded, items))
            with self.assertRaisesRegex(ValueError, "original"):
                load_reader(path, {"id": 2})
        with self.assertRaisesRegex(ValueError, "whole story"):
            rank(model, tok, reader, [("abc " * 200 + self.prompt, self.choices)])

    def test_practice_and_transfer_never_share_prompts(self):
        tok = fit_tokenizer(["abc"], 258)
        practice = list(examples(False))
        check_splits(tok, dict(practice=practice, transfer=list(examples(True))))
        with self.assertRaisesRegex(ValueError, "separate"):
            check_splits(tok, dict(practice=practice, transfer=practice))
