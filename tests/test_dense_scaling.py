import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import torch
from torch.nn import functional as F

from checks.cache_branches import measure as measure_branches
from checks.dense_scale import measure
from haru.architecture import Config, Decoder
from haru.inference import generate
from haru.story_batches import backward
from haru.v4_compare import assess, signed_differences


class DenseScaling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(72)
        self.cfg = Config(vocab=32, width=32, layers=5, heads=4, kv_heads=2, ffn=48, context=12)
        self.model = Decoder(self.cfg).eval()
        self.ids = torch.randint(1, 32, (2, 12))

    def test_generation_work_and_rollover(self):
        tok = Mock()
        tok.encode.side_effect = lambda _: Mock(ids=[3, 4, 5, 6, 7, 8, 9, 10])
        tok.token_to_id.side_effect = {"<pad>": 0, "<eos>": 1}.get
        tok.decode.side_effect = list
        lengths = []
        self.model.blocks[0].register_forward_pre_hook(lambda _, args: lengths.append(args[0].size(1)))
        actual = generate(self.model, tok, "test", 7)
        self.assertEqual(lengths, [8, 1, 1, 1, 1, 12, 12])
        self.assertEqual(actual, generate(self.model, tok, "test", 7, use_cache=False))

    def test_scale_check_includes_the_last_position(self):
        model = Decoder(replace(self.cfg, context=150)).eval()
        result = measure(model, torch.randint(2, 32, (1, 150)))
        self.assertEqual(result["context"], 150)
        self.assertEqual(result["top1_agreement"], 16)
        self.assertLess(result["final_position_error"], 5e-5)
        self.assertEqual(result["cache_bytes"], 5 * 2 * 2 * 150 * 8 * 4)

    def test_cache_parity_and_bounds(self):
        for full in (False, True):
            model = Decoder(replace(self.cfg, full_rope=full)).eval()
            cache = model.new_cache()
            expected = model(self.ids)
            other = model.new_cache()
            for start, end in [(0, 4), (4, 5), (5, 11), (11, 12)]:
                torch.testing.assert_close(cache.step(self.ids[:, start:end]), expected[:, end - 1])
                if start == 0:
                    with self.assertRaises(ValueError):
                        cache.step(self.ids[:1, 4:5])
                    torch.testing.assert_close(other.step(self.ids[:1, :2]), expected[:1, 1])
            with self.assertRaises(ValueError):
                cache.step(self.ids[:, :1])
            self.assertEqual(cache.storage.numel(), 2 * 5 * 2 * 2 * 12 * 8)
            with self.assertRaises(ValueError):
                model.train().new_cache()
        with self.assertRaises(ValueError):
            Decoder(replace(self.cfg, mode="hunsu")).eval().new_cache()

    def test_bounded_cache_rejects_overflow_before_touching_existing_states(self):
        for size in (0, 13, 2.5, True):
            with self.assertRaisesRegex(ValueError, "capacity"):
                self.model.new_cache(capacity=size)
        cache = self.model.new_cache(capacity=5)
        cache.step(self.ids[:, :3])
        self.assertEqual(cache.storage.shape[-2], 5)
        before = cache.storage[..., :3, :].clone()
        with self.assertRaisesRegex(ValueError, "capacity"):
            cache.step(self.ids[:, 3:6])
        self.assertTrue(torch.equal(before, cache.storage[..., :3, :]))
        self.assertEqual(cache.length, 3)
        torch.testing.assert_close(cache.step(self.ids[:, 3:5]), self.model(self.ids[:, :5])[:, -1])

    def test_branches_share_the_prefix_and_keep_later_states_independent(self):
        cache = self.model.new_cache(capacity=10)
        with self.assertRaisesRegex(ValueError, "populated"):
            cache.branch(2)
        prefix = self.ids[:1, :5]
        cache.step(prefix)
        for bad in (0, -1, 1.2):
            with self.assertRaisesRegex(ValueError, "count"):
                cache.branch(bad)
        cache.branch(2)
        with self.assertRaisesRegex(ValueError, "single"):
            cache.branch(3)
        full = torch.cat((prefix.expand(2, -1), self.ids[:, 5:10]), dim=1)
        expected = self.model(full)
        for start, end in [(5, 6), (6, 9), (9, 10)]:
            torch.testing.assert_close(cache.step(full[:, start:end]), expected[:, end - 1])
        self.assertEqual(cache.length, 10)

    def test_branch_measurement_counts_cache_storage_and_predictions(self):
        result = measure_branches(self.model, self.ids[:1, :4], self.ids[:, 4:6])
        self.assertEqual(result["predictions"], 6)
        self.assertEqual(result["top1_agreement"], 6)
        self.assertEqual(result["shared"]["prompt_positions"], 4)
        self.assertEqual(result["independent"]["prompt_positions"], 8)
        self.assertEqual(result["independent"]["final_cache_bytes"], result["shared"]["final_cache_bytes"] * 2)

    def test_original_block_order_and_precision_guard(self):
        model = self.model
        for bypass in (False, True):
            x, rope = model.embed(self.ids)
            for block in model.blocks[:-3]:
                x = block(x, rope)
            if not bypass:
                x = model.blocks[-3](x, rope)
            torch.testing.assert_close(model(self.ids, bypass=bypass), model.readout(x, rope), rtol=0, atol=0)
        cache = model.new_cache()
        cache.step(self.ids[:, :2])
        with torch.autocast("cpu", dtype=torch.bfloat16), self.assertRaises(ValueError):
            cache.step(self.ids[:, 2:3])
        self.assertEqual(cache.length, 2)

    def test_comparison_uses_real_targets(self):
        rows = np.array([[2, 4, 3, 5, 1], [4, 1, 0, 0, 0]], dtype="<u2")
        meta = dict(
            config=asdict(self.cfg),
            pad_id=0,
            hashes={},
            eval_rows=0,
            seed=72,
            order="a",
            batch=2,
            lr=0.001,
            muon_lr=0,
            warmup=1,
            review_every=0,
        )
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            torch.save(
                dict(identity=meta, model=self.model.state_dict(), completed=1, elapsed=1, history=[]),
                root / "resume.pt",
            )
            args = (root, {}, rows, torch.device("cpu"), 2, 0, 2)
            losses, _ = assess(*args)
            with self.assertRaises(ValueError):
                assess(*args, expected_pad=-100)
            batch = torch.tensor(rows.astype(np.int64))
            logits = self.model(batch[:, :-1])
            self.assertAlmostEqual(losses[1], F.cross_entropy(logits[1, :1], batch[1, 1:2]).item(), places=5)
            target = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten(), ignore_index=0)
            summary = signed_differences({"base": losses, "other": [losses[0] - 1, losses[1] + 1]}, "base", [4, 1])
            self.assertAlmostEqual(summary["base"]["nll"], target.item(), places=5)
            self.assertAlmostEqual(summary["other"]["delta"], -0.6)
            self.assertEqual(summary["other"]["fraction_better"], 0.5)
            rows[1, 1] = 0
            with self.assertRaises(ValueError):
                assess(*args)

    def test_chunked_loss_and_gradients(self):
        model = self.model.train()
        targets = self.ids[:, 1:].clone()
        targets[1, 3:] = 0
        for bypass in (False, True):
            logits = model(self.ids[:, :-1], bypass=bypass)
            ref = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=0, reduction="none")
            model.zero_grad()
            ref.sum().backward()
            expected = [p.grad for p in model.parameters()]
            model.zero_grad()
            actual = model.token_losses(self.ids[:, :-1], targets, pad=0, chunk=4, bypass=bypass)
            torch.testing.assert_close(actual, ref.view_as(targets))
            actual.sum().backward()
            for param, grad in zip(model.parameters(), expected, strict=True):
                torch.testing.assert_close(param.grad, grad, atol=2e-5, rtol=2e-5)

    def test_chunked_story_uses_global_token_denominator(self):
        rows = np.array([[2] * n + [1] + [0] * (10 - n) for n in (10, 3, 7)])
        model = self.model.train()
        reference = backward(model, rows, 3, "fixed")
        grads = [p.grad for p in model.parameters()]
        actual = backward(model, rows, 2, "sorted", loss_chunk=4)
        torch.testing.assert_close(actual, reference)
        for param, grad in zip(model.parameters(), grads, strict=True):
            torch.testing.assert_close(param.grad, grad)

    def test_block_recomputation_saves_fewer_activations_and_preserves_gradients(self):
        reference = self.model.train()
        smaller = Decoder(self.cfg, checkpoint_blocks=True)
        smaller.load_state_dict(reference.state_dict())

        def measure_saved(model):
            saved = []
            weights = {p.untyped_storage().data_ptr() for p in model.parameters()}

            def capture(tensor):
                if tensor.untyped_storage().data_ptr() not in weights:
                    saved.append(tensor.numel())
                return tensor

            with torch.autograd.graph.saved_tensors_hooks(capture, lambda t: t):
                loss = model.token_losses(self.ids[:, :-1], self.ids[:, 1:], chunk=5).mean()
            loss.backward()
            return sum(saved), loss.detach()

        before, reference_loss = measure_saved(reference)
        after, actual_loss = measure_saved(smaller)
        self.assertLess(after, before)
        torch.testing.assert_close(actual_loss, reference_loss, rtol=0, atol=0)
        for a, b in zip(reference.parameters(), smaller.parameters(), strict=True):
            torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
        logits = smaller.eval().new_cache().step(self.ids)
        torch.testing.assert_close(logits, reference(self.ids)[:, -1])
        with self.assertRaisesRegex(ValueError, "standard dense"):
            Decoder(replace(self.cfg, mode="loop"), checkpoint_blocks=True)

    def test_unpadded_chunk_keeps_zero_and_recomputes_logits(self):
        model = Decoder(replace(self.cfg, vocab=53))
        labels = self.ids.clone()
        labels[:, 5] = 0
        actual = []

        def capture(tensor):
            actual.append(tensor.shape)
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(capture, lambda t: t):
            losses = model.token_losses(self.ids, labels, chunk=5)
        self.assertFalse(any(len(shape) >= 2 and shape[-1] == model.cfg.vocab for shape in actual))
        ref = F.cross_entropy(model(self.ids).transpose(1, 2), labels, reduction="none")
        torch.testing.assert_close(losses, ref)
