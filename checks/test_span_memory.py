import tempfile
import unittest
from pathlib import Path

import torch

from checks.prompt_compare import probes
from checks.span_panel import controls, transfer
from haru.architecture.span_memory import observations
from haru.span_fit import load_memory, practice, train_memory
from haru.v4_data import fit


class SpanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(practice(73, 3200))
        cls.reader = train_memory(cls.rows, 400, 73)
        cls.tok = fit(["abc"], 258)

    def read(self, prompt):
        source = self.reader.sources(prompt, self.tok)
        if source is None:
            return None
        return source.names[self.reader(source.events).argmax().item()]

    def test_transfer_uses_different_phrases_and_answers(self):
        practice_prompts = {p for p, _ in self.rows}
        practice_answers = {a for _, a in self.rows}
        panel = [(p, a) for _, p, a, _ in transfer()] + [(p, a) for p, a, _ in probes()]
        for p, answer in panel:
            self.assertNotIn(p, practice_prompts)
            self.assertNotIn(answer, practice_answers)
        self.assertGreaterEqual(sum(self.read(p) == a for p, a in panel[:24]), 18)
        self.assertGreaterEqual(sum(self.read(p) == a for p, a in panel[24:]), 18)

    def test_multiple_words_counts_and_corrections(self):
        prompt = "서재에는 금색 방울이 있었어요. 서재에는 이제 종이 한 장이 있어요. 서재에 있는 것은"
        self.assertEqual(observations(prompt)[0], ["금색 방울", "종이"])
        self.assertEqual(self.read(prompt), "종이")
        self.assertEqual(self.read("하나는 초록 우산을 샀어요. 하나가 산 것은"), "초록 우산")

    def test_do_not_copy_without_evidence(self):
        for prompt in [
            *controls(),
            "A story.",
            "어제 있었던 일은",
            "방에는 의자가 있었어요. 방에는 의자가 없어요. 방에 있는 것은",
        ]:
            with self.subTest(prompt=prompt):
                self.assertIsNone(self.read(prompt))

    def test_select_action_and_reversed_location(self):
        p = "선우는 색연필을 깎았어요. 선우는 코트를 벗었어요. "
        self.assertEqual(self.read(p + "선우가 깎은 물건은"), "색연필")
        self.assertEqual(self.read(p + "선우가 벗은 물건은"), "코트")
        self.assertIsNone(self.read(p + "선우가 받은 물건은"))
        self.assertEqual(self.read("물통은 마루에 있어요. 볼펜은 다락에 있어요. 마루에 있는 것은"), "물통")

    def test_training_and_load_validation(self):
        with self.assertRaises(ValueError):
            train_memory([("짧은 글", "가방")], 1, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "span.pt"
            state = dict(binding={"id": 1}, format="span-memory-v2", reader=self.reader.state_dict())
            torch.save(state, path)
            loaded = load_memory(path, {"id": 1})
            self.assertFalse(loaded.training)
            with self.assertRaisesRegex(ValueError, "matching"):
                load_memory(path, {"id": 2})
            state["reader"]["rank.0.weight"] = torch.full_like(state["reader"]["rank.0.weight"], float("nan"))
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                load_memory(path, {"id": 1})
