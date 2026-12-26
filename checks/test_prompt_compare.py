import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from checks.haru_family import NAMES
from checks.prompt_compare import PROMPTS, complete, display, prepare, probes, score_probes
from checks.prompt_report import combine, markdown, metrics, repeats
from haru.architecture import Decoder
from haru.architecture.reasoning import EFFORTS, ReasoningDecoder
from tests.test_reasoning import small_config


class PromptTests(unittest.TestCase):
    def test_extended_report_requires_all_models_and_all_review_depths(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "panel.json"
            answers = [dict(text=a) for _, a, _ in probes()]
            stories = [dict(text="abc", stop="eos", tokens=3)] * len(PROMPTS)
            entries = {
                k: dict(passes=n, stories=stories, answers=answers, recall=score_probes(answers))
                for k, n in EFFORTS.items()
            }
            models = {
                name: dict(outputs=entries if name.startswith("haru") else {"none": entries["none"]}) for name in NAMES
            }
            report = dict(prompts=PROMPTS, probes=list(probes()), decoding="greedy", max_new_tokens=48, models=models)
            path.write_text(json.dumps(report))
            records, summary = combine([path])
            self.assertIn("v4 Large (3 epochs)", markdown(records, summary))
            del models["v1"]
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                combine([path])

    @patch("checks.prompt_compare.load_review", side_effect=ValueError("different dense checkpoint"))
    @patch("checks.prompt_compare.load_base")
    @patch("checks.prompt_compare.Codec")
    def test_continued_large_never_uses_the_original_reviewer(self, codec, load, review):
        base = SimpleNamespace(eval=lambda: "model")
        load.return_value = base, {"continuation": {}}, {"base_sha256": "hash"}
        with self.assertRaisesRegex(ValueError, "different dense checkpoint"):
            prepare("haru_large_epoch3", True)
        self.assertEqual(prepare("haru_large_epoch3", False), ("model", None, codec.return_value, dict(weights="hash")))
        self.assertEqual(load.call_args.args[1], Path("runs/haru_large-epoch3/best.pt"))
        self.assertEqual(review.call_args.args[2], Path("runs/prompt-review/haru_large_epoch3/review.pt"))
        with self.assertRaisesRegex(ValueError, "matching Large"):
            prepare("haru_large", False)

    def test_literal_repetition_and_changed_outputs(self):
        self.assertEqual(repeats("abcdefghij abcdefghij"), (1, 11))
        answers = [dict(text=a) for _, a, _ in probes()]
        row = dict(text="abc", stop="eos")
        base = dict(answers=answers, stories=[row] * 4, recall=score_probes(answers))
        changed = dict(base, stories=[row] * 3 + [dict(row, text="new")])
        scores = metrics(changed, base)
        self.assertEqual(scores["changed_stories"], 1)
        self.assertEqual(scores["changed_probes"], 0)
        self.assertEqual(scores["strict"], 12)

    def test_display_preserves_unfinished_text(self):
        row = dict(text=" 별빛이", tokens=2, stop="limit")
        text = display("haru", "none", ["밤에"], dict(passes=0, stories=[row]))
        self.assertIn("> 밤에\n 별빛이\n(2 tokens, limit)", text)

    def test_swap_both_inputs_and_reject_ambiguous_text(self):
        rows = [dict(text=target) for _, target, _ in probes()]
        self.assertEqual(score_probes(rows), dict(total=24, correct=24, pairs=12, strict=12))
        rows[0]["text"] = "연필과 단추"
        self.assertEqual(score_probes(rows)["strict"], 11)

    def test_unequal_prefixes_match_separate_generation(self):
        torch.manual_seed(81)
        base = Decoder(small_config()).eval()
        tok = SimpleNamespace(decode=lambda ids: "".join(chr(i + 64) for i in ids))
        codec = SimpleNamespace(tok=tok, encode=lambda text: [ord(c) - 64 for c in text])
        models = base, ReasoningDecoder(base).eval(), codec, {}
        for effort in ("none", "high"):
            inputs = ["BC", "DEFGH"]
            batch = complete("haru", models, inputs, effort, 4)
            self.assertEqual(batch, [complete("haru", models, [p], effort, 4)[0] for p in inputs])
        with self.assertRaises(ValueError):
            complete("haru", (base, None, codec, {}), ["BC"], "low", 2)
