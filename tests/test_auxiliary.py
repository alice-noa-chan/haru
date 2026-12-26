import unittest
from dataclasses import replace
from unittest.mock import Mock

import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.auxiliary import ARMS, early_logits, forward_states, objective
from tests.test_reasoning import small_config


class AuxiliaryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(192)
        self.model = Decoder(replace(small_config(), layers=11))
        self.rows = torch.randint(0, 32, (3, 12))

    def test_second_pass_only_changes_the_training_branch(self):
        ids = self.rows[:, :-1]
        dense = self.model(ids)
        hook = Mock(return_value=None)
        handle = self.model.blocks[6].register_forward_hook(hook)
        final, early = forward_states(self.model, ids, revisit=True)
        handle.remove()
        self.assertEqual(hook.call_count, 2)
        torch.testing.assert_close(F.linear(self.model.norm(final), self.model.embedding.weight), dense, rtol=0, atol=0)
        short, partial = forward_states(self.model, ids[:, :6], revisit=True)
        torch.testing.assert_close(final[:, :6], short)
        torch.testing.assert_close(early[:, :6], partial)
        injected, _ = forward_states(self.model, ids, revisit=True, inject=True)
        self.assertFalse(torch.equal(injected, final))
        with self.assertRaises(ValueError):
            forward_states(self.model, ids, inject=True)

    def test_same_labels_and_shorter_future_prefix(self):
        dense = self.model(self.rows[:, :-1])
        reference = F.cross_entropy(dense.flatten(0, 1), self.rows[:, 1:].flatten())
        for arm in ARMS:
            main, extra = objective(self.model, self.rows, arm)
            torch.testing.assert_close(main, reference, rtol=0, atol=0)
            end = -2 if arm == "future" else -1
            _, states = forward_states(self.model, self.rows[:, :end], revisit=arm == "revisit")
            logits = early_logits(self.model, states[:, -10:])
            torch.testing.assert_close(extra, F.cross_entropy(logits.flatten(0, 1), self.rows[:, 2:].flatten()))

    def test_auxiliary_gradients_stop_after_seven(self):
        _, extra = objective(self.model, self.rows, "revisit")
        extra.backward()
        self.assertIsNone(self.model.norm.weight.grad)
        self.assertIsNone(self.model.blocks[7].out.weight.grad)
        self.assertGreater(self.model.blocks[6].out.weight.grad.norm().item(), 0)
        unseen = list(set(range(32)) - set(self.rows[:, :-1].flatten().tolist()))
        self.assertGreater(len(unseen), 0)
        self.assertTrue((self.model.embedding.weight.grad[unseen] == 0).all())
