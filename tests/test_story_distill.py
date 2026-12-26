import unittest

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture import Config, Decoder
from haru.story_distill import StoryDistillation, expansion, projected_kl, row_map


def vocab(tokens, merges):
    return dict(
        normalizer=None,
        pre_tokenizer={},
        decoder={},
        added_tokens=[],
        model=dict(type="BPE", vocab={x: i for i, x in enumerate(tokens)}, merges=merges),
    )


class DistillTests(unittest.TestCase):
    def setUp(self):
        base = ["pad", "eos", "a", "b", "c"]
        self.s = vocab(base, [])
        self.t = vocab([*base, "ab", "abc"], [["a", "b"], ["ab", "c"]])
        self.parts = expansion(self.s, self.t)
        self.student = np.array([[2, 3, 4, 3, 1], [4, 2, 3, 1, 0]], dtype="<u2")
        self.teacher = np.array([[6, 3, 1, 0, 0], [4, 5, 1, 0, 0]], dtype="<u2")

    def test_nested_and_mismatched_tokens(self):
        self.assertEqual(self.parts[-1], [2, 3, 4])
        self.t["model"]["vocab"]["b"] = 4
        with self.assertRaises(ValueError):
            expansion(self.s, self.t)
        with self.assertRaisesRegex(ValueError, "Different story tokens"):
            row_map(self.student, np.array([[6, 4, 1, 0, 0], self.teacher[1]]), self.parts)

    def test_split_stories_are_never_mixed(self):
        multi = np.array([[2, 3, 0, 0, 0], [3, 4, 3, 1, 0], self.student[1]])
        self.assertEqual(row_map(multi, self.teacher, self.parts).tolist(), [-1, -1, 1])

    def test_probability_mass_and_gradient(self):
        teacher = torch.tensor([[0.1, 0.2, 0.3, 0.4]]).log().mul(2).requires_grad_()
        student = torch.randn(1, 3, requires_grad=True)
        actual = projected_kl(student, teacher, torch.tensor([0, 1, 2, 2]))
        expected = 4 * F.kl_div((student / 2).log_softmax(-1), torch.tensor([[0.1, 0.2, 0.7]]), reduction="sum")
        torch.testing.assert_close(actual, expected)
        actual.backward()
        self.assertTrue(torch.isfinite(student.grad).all())
        self.assertIsNone(teacher.grad)

    def test_only_use_logits_after_equal_prefixes_in_shuffled_rows(self):
        def build(size):
            return Decoder(Config(vocab=size, layers=4, heads=4, kv_heads=2, width=32, ffn=64))

        teacher, student = build(7), build(5)
        kd = StoryDistillation(teacher, self.student, self.teacher, self.parts, {})
        indices = np.array([1, 0])
        rows = self.student[indices]
        targets, pos = kd.teacher_batch(indices, np.array([3, 4]))
        self.assertEqual(pos.tolist(), [0, 2, 5, 6])
        expected = teacher(torch.tensor(self.teacher[indices, :2], dtype=torch.long))
        torch.testing.assert_close(targets, expected.flatten(0, 1))
        value = kd.backward(student, rows, indices, torch.amp.GradScaler("cuda", enabled=False), torch.float32)
        ids = torch.tensor(rows, dtype=torch.long)
        mask = ids[:, 1:] > 0
        logits = student(ids[:, :-1])[mask]
        ce = F.cross_entropy(logits, ids[:, 1:][mask], reduction="none")
        expected = 0.5 * (ce[pos].sum() + projected_kl(logits[pos], targets, kd.first)) + ce[[1, 3, 4]].sum()
        torch.testing.assert_close(value, expected / 7)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in teacher.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters()))
