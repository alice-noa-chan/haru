import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from haru.architecture import Decoder
from haru.joint_eval import evaluate, load_arm
from haru.joint_trial import ARMS, make_arm
from haru.reasoning_io import digest
from test_reasoning import small_config


class JointEvaluationTests(unittest.TestCase):
    def test_off_and_independent_baseline(self):
        base = Decoder(small_config())
        models = {k: make_arm(base, k, 7) for k in ARMS}
        rows = np.random.default_rng(5).integers(32, size=(5, 9))
        with torch.no_grad():
            models["middle"].reader.edit[-1].weight.normal_()
            models["last"].base.embedding.weight.mul_(2)
        result = evaluate(models, rows)
        self.assertEqual(result["targets"], 40)
        self.assertEqual(result["against_dense"]["middle_off"]["delta_nll"], 0)
        self.assertNotEqual(result["against_own_draft"]["middle"]["delta_nll"], 0)
        self.assertEqual(result["against_own_draft"]["last"]["delta_nll"], 0)
        self.assertNotEqual(result["against_dense"]["last"]["delta_nll"], 0)
        for key, row in result["against_dense"].items():
            self.assertEqual(
                row["correct"], result["against_dense"]["dense"]["correct"] + row["fixes"] - row["regressions"]
            )

    def test_reject_crossed_weights_and_tampering(self):
        base = Decoder(small_config())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dense.pt"
            torch.save(dict(model=base.state_dict(), arm="dense", settings=dict(seed=7)), path)
            report = dict(settings=dict(seed=7), results=dict(dense=dict(sha256=digest(path))))
            self.assertFalse(load_arm(path, report, "dense", base).training)
            report["settings"]["seed"] = 8
            with self.assertRaisesRegex(ValueError, "same run"):
                load_arm(path, report, "dense", base)
            path.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "digest"):
                load_arm(path, report, "dense", base)
