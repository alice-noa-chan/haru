import unittest
from unittest.mock import patch

import torch

from haru.architecture import Decoder
from haru.schedule_trial import fit, indices, optimizers, precision
from tests.test_reasoning import small_config


class ScheduleTrialTests(unittest.TestCase):
    def test_native_precision(self):
        self.assertEqual(precision(torch.device("cpu")), torch.float32)
        with patch("torch.cuda.get_device_capability", return_value=(7, 5)):
            self.assertEqual(precision(torch.device("cuda")), torch.float16)
        with patch("torch.cuda.get_device_capability", return_value=(8, 0)):
            self.assertEqual(precision(torch.device("cuda")), torch.bfloat16)

    def test_order_and_holdout(self):
        a, v = indices(50, 40, 42, 6, 4, 0, 20)
        b, w = indices(50, 40, 42, 12, 4, 20, 20)
        self.assertTrue((a == b[:6]).all())
        self.assertFalse(set(v) & set(w))
        self.assertEqual(len(set(b.ravel())), 48)
        with self.assertRaises(ValueError):
            indices(50, 40, 42, 13, 4, 0, 20)

    def test_paired_initial_loss_and_measurements(self):
        x = torch.randint(32, (4, 2, 8))
        valid = torch.randint(32, (5, 8))
        first = []
        for arm in ("dense", "cosine", "late", "detached", "final"):
            torch.manual_seed(123)
            base = Decoder(small_config())
            r = fit(base, arm, x, valid, dict(seed=123, warmup=1, muon=0.0, lr=0.001))
            first.append(r["initial_loss"])
            self.assertEqual(set(r["checkpoints"]), {"1", "2", "4"})
            self.assertEqual(len(r["checkpoints"]["4"]["rows"]), 5)
            self.assertEqual(
                r["checkpoints"]["4"]["correct"], int((base(valid[:, :-1]).argmax(-1) == valid[:, 1:]).sum())
            )
        self.assertEqual(len(set(first)), 1)

    def test_optimizer_partition(self):
        model = Decoder(small_config())
        for muon in (0.0, 0.01):
            opts = optimizers(model, None, 0.001, muon)
            ids = [id(p) for opt in opts for g in opt.param_groups for p in g["params"]]
            self.assertEqual(len(set(ids)), len(ids))
            self.assertEqual(set(ids), set(map(id, model.parameters())))
