import unittest
from types import SimpleNamespace

import torch

from checks.prompt_compare import complete
from checks.span_trial import measure, stress
from haru.architecture import Config, Decoder
from haru.architecture.reasoning import ReasoningDecoder
from haru.inference import generate_ids
from haru.span_fit import practice, train_memory
from haru.v4_data import fit


class SpanGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(37)
        cls.base = Decoder(Config(vocab=258, width=16, heads=2, kv_heads=1, layers=4, ffn=32, context=512)).eval()
        cls.tok = fit(["abc"], 258)
        cls.memory = train_memory(practice(73, 1024), 250, 73)

    def test_full_cached_and_batched_generation_agree_at_different_lengths(self):
        codec = SimpleNamespace(tok=self.tok, encode=lambda text: self.tok.encode(text).ids)
        review = ReasoningDecoder(self.base).eval()
        prompts = [
            "여울은 지도를 샀어요. 여울이 산 것은",
            "옛날 옛적에",
            "아침이 왔어요. 여울은 커피를 샀어요. 여울이 산 것은",
        ]
        for effort, model in (("none", self.base), ("low", review)):
            options = {} if effort == "none" else dict(effort=effort)
            batch = complete("haru", (self.base, review, codec, {}), prompts, effort, 9, memory=self.memory)
            for prompt, row in zip(prompts, batch, strict=True):
                args = model, self.tok, prompt, 9
                full = generate_ids(*args, use_cache=False, memory=self.memory, **options)
                self.assertEqual(full, generate_ids(*args, memory=self.memory, **options))
                self.assertEqual(self.tok.decode(full), prompt + row["text"])
            self.assertTrue(batch[0]["text"].startswith(" 지도"))
            self.assertTrue(batch[2]["text"].startswith(" 커피"))
            self.assertEqual(batch[1], complete("haru", (self.base, review, codec, {}), prompts[1:2], effort, 9)[0])

    def test_reject_multiple_sources_and_cropping(self):
        with self.assertRaisesRegex(ValueError, "one pointer"):
            generate_ids(self.base, self.tok, "시작", 8, memory=self.memory, pointer=self.memory)
        with self.assertRaisesRegex(ValueError, "context"):
            generate_ids(self.base, self.tok, "시작", 512, memory=self.memory)
        with self.assertRaisesRegex(ValueError, "require span memory"):
            generate_ids(self.base, self.tok, "시작", 8, short_answer=True)

    def test_short_answers_end_at_the_selected_span_only(self):
        codec = SimpleNamespace(tok=self.tok, encode=lambda text: self.tok.encode(text).ids)
        inputs = [
            "봄비는 달력을 샀어요. 여울은 유리병을 샀어요. " + q
            for q in ("봄비가 산 것은", "여울이 산 것은", "두 친구는")
        ]
        models = self.base, None, codec, {}
        rows = complete("haru", models, inputs, "none", 16, memory=self.memory, short_answer=True)
        self.assertEqual([r["text"] for r in rows[:2]], [" 달력", " 유리병"])
        self.assertTrue(all(r["stop"] == "eos" for r in rows[:2]))
        self.assertEqual(rows[-1], complete("haru", models, inputs[-1:], "none", 16)[0])
        for prompt, row in zip(inputs, rows, strict=True):
            ids = generate_ids(self.base, self.tok, prompt, 16, memory=self.memory, short_answer=True)
            self.assertEqual(self.tok.decode(ids), prompt + row["text"])

    def test_stress_uses_both_orders_and_rejects_foils(self):
        rows = list(stress())
        answers = [dict(text=a) for _, _, a, _ in rows]
        self.assertEqual(measure(rows, answers)["two_relations"]["strict"], 4)
        answers[0]["text"] += rows[0][3]
        self.assertEqual(measure(rows, answers)["two_relations"]["strict"], 3)
        self.assertEqual(measure(rows, answers)["reversed"]["strict"], 4)
