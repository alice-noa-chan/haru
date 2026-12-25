import unittest

import torch
from torch.nn import functional as F

from haru.architecture import Config, Decoder
from haru.architecture.story_writer import EndingJudge, StoryWriter


class WriterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.writer = StoryWriter(16, [1, 4, 6], channels=12)

    def test_frozen_tail_loss_and_gradients_match_full_vocabulary(self):
        logits = torch.randn(2, 3, 17)
        delta = torch.randn(2, 3, 3, requires_grad=True)
        targets = torch.tensor([[1, 4, 6], [4, 1, -100]])
        full = F.cross_entropy(self.writer.combine(logits, delta).flatten(0, 1), targets.flatten())
        small = self.writer.loss(self.writer.compress(logits), delta, targets)
        torch.testing.assert_close(small, full)
        torch.testing.assert_close(torch.autograd.grad(full, delta)[0], torch.autograd.grad(small, delta)[0])
        with self.assertRaisesRegex(ValueError, "real target"):
            self.writer.loss(self.writer.compress(logits), delta, targets.fill_(8))

    def test_cache_and_recurrent_state_match_full_sequence(self):
        model = Decoder(Config(vocab=32, width=16, heads=2, kv_heads=1, layers=4, ffn=32, context=12)).eval()
        ids = torch.randint(0, 32, (2, 6))
        hidden = model.norm(model.dense_states(ids))
        prev = model.embedding(ids)
        context = torch.randn(2, 32)
        plan = torch.tensor([0, 1])
        initial, _ = self.writer(hidden, prev, context, plan)
        torch.testing.assert_close(self.writer.combine(model(ids), initial), model(ids))
        torch.nn.init.normal_(self.writer.output.weight)
        full, _ = self.writer(hidden, prev, context, plan)
        cache = model.new_cache()
        state = None
        with torch.inference_mode():
            for i in range(ids.size(1)):
                logits, h = cache.step(ids[:, i : i + 1], return_hidden=True)
                step, state = self.writer(h[:, None], prev[:, i : i + 1], context, plan, state)
                torch.testing.assert_close(h, hidden[:, i])
                torch.testing.assert_close(logits, model(ids)[:, i])
                torch.testing.assert_close(step[:, 0], full[:, i])

    def test_judge_is_equivariant_to_candidate_order(self):
        judge = EndingJudge(16)
        goal, texts, owner = torch.randn(2, 32), torch.randn(2, 4, 16), torch.rand(2, 4)
        scores = judge(goal, texts, owner)
        torch.testing.assert_close(scores.flip(1), judge(goal, texts.flip(1), owner.flip(1)))
