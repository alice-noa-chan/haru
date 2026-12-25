import tempfile
import unittest
from pathlib import Path

import torch

from checks.story_copy import practice
from checks.story_events import challenge, handoffs, longer_chains, varied_practice
from checks.story_memory import check_splits
from haru.architecture import Config, Decoder
from haru.architecture.story_pointer import StoryPointer, copy_distribution
from haru.inference import generate_ids
from haru.story_copy import load_pointer, train_pointer
from haru.v4_data import fit


class StoryPointerTests(unittest.TestCase):
    def test_last_occurrence_respects_real_lengths_and_ignores_earlier_letters(self):
        reader = StoryPointer(["a"], latest=True)
        events = torch.zeros(2, 4, 8)
        events[:, [0, 2], 2] = 1
        events[1, 0, 7] = 1
        events[1, 3, 2] = 1
        scores = reader(events, torch.tensor([3, 3]))
        torch.testing.assert_close(scores[0], scores[1])
        older = reader(events[:1])
        self.assertLess(older.item(), scores[0].item())
        older.backward()
        self.assertLess(reader.decay.grad.item(), 0)

    def test_chained_handoffs_track_actual_sender_and_hold_back_longer_stories(self):
        tok = fit(["abc"], 258)
        train = list(handoffs())
        check_splits(tok, {"practice": [("", [p], []) for p, _ in train], "longer": list(longer_chains())})
        for i in range(0, len(train), 4):
            group = train[i : i + 4]
            self.assertEqual(group[0][1], group[2][1])
            self.assertNotEqual(group[1][1], group[3][1])
            for prompt, answer in (group[1], group[3]):
                self.assertTrue(prompt.split(". ")[1].startswith(answer + "는 "))

    def test_new_scenes_and_smaller_alphabet(self):
        tok = fit(["abc"], 258)
        train = list(varied_practice())
        cases = list(challenge())
        check_splits(tok, {"practice": [("", [p], []) for p, _ in train], "challenge": cases})
        self.assertEqual(len(cases), 24)
        pointer = train_pointer(tok, train[:8], 1, reduced=True)
        self.assertEqual(len(pointer.symbols), 2)
        for _, pair, choices in cases:
            for prompt, choice in zip(pair, choices, strict=True):
                self.assertIn(choice, pointer.sources(prompt, tok).names)

    def test_learn_save_and_generate_without_choices(self):
        torch.manual_seed(7)
        tok = fit(["abc"], 258)
        model = Decoder(Config(vocab=258, width=16, heads=2, kv_heads=1, layers=4, ffn=32, context=512)).eval()
        rows = list(practice())[:4]
        pointer = train_pointer(tok, rows, 50)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "pointer.pt"
            torch.save(dict(binding={"id": 1}, symbols=pointer.symbols, pointer=pointer.state_dict()), path)
            head = load_pointer(path, {"id": 1})
            with self.assertRaisesRegex(ValueError, "original"):
                load_pointer(path, {"id": 2})
        prompt, target = rows[0]
        ids = generate_ids(model, tok, prompt, 18, pointer=head)
        self.assertTrue(tok.decode(ids).startswith(prompt + " " + target))
        self.assertEqual(ids, generate_ids(model, tok, prompt, 18, use_cache=False, pointer=head))
        with self.assertRaisesRegex(ValueError, "complete prompt"):
            generate_ids(model, tok, prompt, 512, pointer=head)
        with self.assertRaisesRegex(ValueError, "Missing source"):
            train_pointer(tok, [(prompt, "missing")], 1)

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
