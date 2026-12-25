import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

from checks.story_preflight import check, gradient_norm
from checks.writing_data import practice
from haru.architecture import Config, Decoder
from haru.architecture.story_pointer import StoryPointer
from haru.architecture.story_writer import EndingJudge, StoryWriter
from haru.story_compose import compose, load_heads
from haru.story_copy import train_pointer
from haru.story_writing import Example, Request, StoryInputs, actions, fit_judge, fit_writer, teacher_batch
from haru.utf8_sampling import utf8_table
from haru.v4_data import fit


class WriterTests(unittest.TestCase):
    def test_check_all_actions_at_one_checkpoint_and_obey_the_cap(self):
        inputs, rows = self.tiny()
        for target in (0, 1, float("nan")):
            with self.assertRaisesRegex(ValueError, "probability"):
                fit_writer(inputs, rows, steps=2, min_probability=target)
        _, losses = fit_writer(inputs, rows, steps=21, batch=1, min_probability=1e-12)
        self.assertEqual(len(losses), 20)
        _, losses = fit_writer(inputs, rows, steps=11, min_probability=0.9999999)
        self.assertEqual(len(losses), 11)

    def test_action_losses_keep_the_worst_token_and_skip_padding(self):
        writer = StoryWriter(16, [2, 5])
        compressed = torch.tensor([[[9.0, 0, 0], [0, -4.0, 0], [0, 0, 0]]])
        delta = torch.zeros(1, 3, 2)
        labels = torch.tensor([[2, 5, -100]])
        values = writer.loss(compressed, delta, labels, reduction="none")
        self.assertEqual(values.shape, (2,))
        self.assertGreater(float(values.max()), 4)
        torch.testing.assert_close(writer.loss(compressed, delta, labels), values.mean())

    def test_preflight_replays_copy_and_leaves_model_weights_unchanged(self):
        inputs, _ = self.tiny()
        model = Decoder(Config(vocab=258, width=16, heads=2, kv_heads=1, layers=4, ffn=32, context=512))
        before = {k: p.detach().clone() for k, p in model.named_parameters()}
        result = check(model, inputs.tokenizer, practice()[:2])
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertGreater(result["cache"]["copy_tokens"], 1)
        self.assertEqual(set(result["gradient_norms"]), {"pointer", "writer", "judge"})
        for k, p in model.named_parameters():
            torch.testing.assert_close(p, before[k])
        with self.assertRaisesRegex(ValueError, "Missing"):
            gradient_norm(model)

    def test_goal_control_ignores_dense_state_and_question_but_keeps_goal(self):
        writer = StoryWriter(16, [1, 4, 6], goal_only=True)
        torch.nn.init.normal_(writer.output.weight)
        prev = torch.randn(2, 3, 16)
        hidden = torch.randn_like(prev)
        ctx = torch.randn(2, 32)
        plan = torch.tensor([0, 1])
        expected, _ = writer(hidden, prev, ctx, plan)
        ctx[:, 16:] += 10
        changed, _ = writer(hidden * 4, prev, ctx, plan)
        torch.testing.assert_close(expected, changed)
        ctx[:, :16] += 10
        self.assertFalse(torch.allclose(expected, writer(hidden, prev, ctx, plan)[0]))

    def test_copy_action_preserves_offsets_and_handles_ambiguous_words(self):
        self.assertEqual(actions([3, 4, 5, 6, 4, 5], [4, 5], 20, 1), ([3, 20, 6, 20, 1], [0, 1, 3, 4, 6]))
        inputs, rows = self.tiny()
        self.assertEqual(inputs.shared_word(rows[0].request), inputs.ids(" 수건을"))
        many = Request("goal", "모아가 수건을 들었어요. 모아가 수건을 들고")
        self.assertEqual(inputs.shared_word(many), [])

    def test_plans_can_copy_at_different_positions_without_losing_cache_alignment(self):
        inputs, rows = self.tiny()
        request = rows[0].request
        inputs.pointer = train_pointer(inputs.tokenizer, [(request.story, "모아")], 30)
        rows = [Example(request, i, "모아", body, ()) for i, body in enumerate(["A 수건을!", "BB 수건을?"])]
        writer, _ = fit_writer(inputs, rows, steps=120, copy_word=True)
        result = compose(inputs, writer, EndingJudge(16), request, utf8_table(inputs.tokenizer))
        self.assertEqual([r["text"] for r in result["endings"]], ["모아A 수건을!", "모아BB 수건을?"])

    def test_reload_and_generate_two_plans_without_reference_answers(self):
        inputs, rows = self.tiny()
        request = rows[0].request
        inputs.pointer = train_pointer(inputs.tokenizer, [(request.story, "모아")], 30)
        writer, _ = fit_writer(inputs, rows, steps=120)
        judge, _ = fit_judge(inputs, rows, steps=10)
        table = utf8_table(inputs.tokenizer)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "heads.pt"
            torch.save(
                dict(
                    binding={"id": 0},
                    tokens=writer.token_ids.tolist(),
                    writer=writer.state_dict(),
                    judge=judge.state_dict(),
                ),
                path,
            )
            with self.assertRaisesRegex(ValueError, "original"):
                load_heads(path, inputs, {"id": 1})
            writer, judge = load_heads(path, inputs, {"id": 0})
        result = compose(inputs, writer, judge, request, table)
        self.assertEqual(result["actor"], "모아")
        self.assertEqual([r["text"] for r in result["endings"]], ["모아one", "모아two more"])
        self.assertIn(result["pick"], (0, 1))
        short = compose(inputs, writer, judge, request, table, budget=1)
        self.assertIsNone(short["pick"])
        with self.assertRaisesRegex(ValueError, "budget"):
            compose(inputs, writer, judge, request, table, budget=256)

    def tiny(self):
        model = Decoder(Config(vocab=258, width=16, heads=2, kv_heads=1, layers=4, ffn=32, context=256))
        inputs = StoryInputs(model.eval().requires_grad_(False), fit(["abc"], 258), StoryPointer([]))
        request = Request("A goal.", "모아가 수건을 들었어요. 수건을 쓰려고")
        rows = [Example(request, i, "모아", body, (("모아", "wrong"),)) for i, body in enumerate(["one", "two more"])]
        return inputs, rows

    def test_teacher_forcing_includes_actor_boundary_and_eos(self):
        inputs, rows = self.tiny()
        before = inputs.model.embedding.weight.clone()
        writer, losses = fit_writer(inputs, rows, steps=4)
        hidden, _, _, _, _, labels = teacher_batch(inputs, writer, rows)
        for i, item in enumerate(rows):
            prefix = inputs.ids(item.request.prompt) + inputs.ids(" " + item.actor)
            ids = torch.tensor([prefix + inputs.ids(item.body)])
            direct = inputs.model.norm(inputs.model.dense_states(ids))[0, len(prefix) - 1 :]
            torch.testing.assert_close(hidden[i, labels[i] != -100], direct)
            self.assertEqual(labels[i, labels[i] != -100].tolist(), inputs.ids(item.body) + [inputs.eos])
        self.assertLess(losses[-1], losses[0])
        _, judge_losses = fit_judge(inputs, rows, steps=5)
        self.assertLess(judge_losses[-1], judge_losses[0])
        torch.testing.assert_close(before, inputs.model.embedding.weight)
        self.assertTrue(all(p.grad is None for p in inputs.model.parameters()))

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
