import hashlib
import json
import tempfile
import unittest
from argparse import Namespace
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from haru.architecture.reasoning import ReviewOutput
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_review
from haru.train_reasoning import parent_shuffle, review_loss, review_rows, train, unused_rows
from tests.test_reasoning import small_config


class ReviewTrainingTests(unittest.TestCase):
    def test_replay_parent_requires_matching_training_data_and_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "parent.pt"
            source = dict(
                updates=4, seed=7, batch=2, config={}, hashes={"train.bin": "abc"}, product={"profile": "haru_large"}
            )
            torch.save(dict(completed=4, identity=source), path)
            origin = dict(parent_sha256=digest(path), previous_updates=4)
            continued = dict(source, seed=8, updates=8, continuation=origin)
            self.assertEqual(parent_shuffle(continued, path), source)
            for invalid in (
                source,
                dict(continued, hashes={}),
                dict(continued, continuation=dict(origin, parent_sha256="wrong")),
            ):
                with self.assertRaises(ValueError):
                    parent_shuffle(invalid, path)

    def test_replay_only_uses_verified_training_indices(self):
        seen = np.random.default_rng(7).permutation(10)[:8]
        identity = dict(seed=7, batch=2, updates=4, order=hashlib.sha256(seen.astype("<i8").tobytes()).hexdigest())
        rows = review_rows(identity, 10, 8, 42, True)
        self.assertEqual(set(rows), set(seen))
        np.testing.assert_array_equal(rows, review_rows(identity, 10, 8, 42, True))
        with self.assertRaises(ValueError):
            review_rows(identity, 10, 8, 42, False)
        with self.assertRaises(ValueError):
            review_rows(dict(identity, order="wrong"), 10, 8, 42, True)

    def test_gate_uses_benefit_and_ignores_padding(self):
        before = torch.zeros(1, 3, 2)
        candidate = torch.tensor([[[0.0, 1.0], [1.0, 0.0], [100.0, -100.0]]], requires_grad=True)
        gate = torch.zeros(1, 3, requires_grad=True)
        out = ReviewOutput(before, before, candidate, gate, torch.ones_like(gate))
        review_loss(out, torch.tensor([[1, 1, 0]]), 0).backward()
        self.assertLess(gate.grad[0, 0], 0)
        self.assertGreater(gate.grad[0, 1], 0)
        self.assertEqual(gate.grad[0, 2], 0)
        self.assertTrue((candidate.grad[0, 2] == 0).all())

    def test_train_reload_and_reject_mismatched_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            profile = replace(load_profile("haru"), config=small_config())
            args = Namespace(
                profile="haru",
                base=root / "base.pt",
                data=root,
                output=root / "weights",
                updates=12,
                batch=1,
                lr=0.001,
                device="cpu",
                seed=42,
            )
            tokenizer = root / "tokenizer.json"
            tokenizer.write_bytes(b"test")
            rows = np.array([[1, 3, 4, 1, 0]] * 16, dtype="<u2")
            rows.tofile(root / "train.bin")
            rows[:1].tofile(root / "valid.bin")
            hashes = {p.name: digest(p) for p in root.iterdir()}
            manifest = dict(
                profile="haru",
                length=4,
                train=dict(windows=16),
                valid=dict(windows=1),
                vocab=32,
                pad_id=0,
                sha256=hashes,
            )
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            order = np.random.default_rng(1).permutation(16)
            config = asdict(profile.config)
            identity = dict(
                config=config,
                product=profile.identity(),
                hashes=hashes,
                pad_id=0,
                batch=2,
                updates=2,
                seed=1,
                order=hashlib.sha256(order[:4].astype("<i8").tobytes()).hexdigest(),
            )
            torch.save(
                dict(
                    model=profile.build().state_dict(),
                    identity=identity,
                    config=config,
                    tokenizer_sha256=digest(tokenizer),
                ),
                args.base,
            )
            self.assertEqual(unused_rows(identity, 16, 12).tolist(), order[4:].tolist())
            with self.assertRaises(ValueError):
                unused_rows(identity, 16, 13)
            with patch("haru.train_reasoning.load_profile", return_value=profile):
                train(args)
            base, _, binding = load_base(profile, args.base, tokenizer)
            path = args.output / "review.pt"
            result = torch.load(path, weights_only=True)
            self.assertEqual(result["training"]["tokens"], 36)
            self.assertNotIn("base", result)
            model = load_review(base, binding, path)
            ids = torch.tensor([[1, 3]])
            self.assertTrue(torch.equal(model(ids), base(ids)))
            self.assertTrue(torch.isfinite(model(ids, effort="xhigh")).all())
            with self.assertRaises(ValueError):
                load_review(base, dict(binding, base_sha256="wrong"), path)
            with self.assertRaises(ValueError):
                load_base(replace(profile, key="sora"), args.base, tokenizer)
            tokenizer.write_bytes(b"different")
            with self.assertRaises(ValueError):
                load_base(profile, args.base, tokenizer)
