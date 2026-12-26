import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture import Decoder
from haru.architecture.auxiliary import ARMS
from haru.aux_eval import evaluate, validation
from haru.aux_train import info, load_arm
from haru.reasoning_io import digest
from tests.test_reasoning import small_config


class EvaluationTests(unittest.TestCase):
    def test_ordinary_inference_and_disjoint_samples(self):
        torch.manual_seed(44)
        models = {k: Decoder(replace(small_config(), layers=11)).eval() for k in ("dense", *ARMS)}
        rows = torch.randint(0, 32, (4, 17))
        r = evaluate(models, rows)
        for k, base in models.items():
            logits = base(rows[:, :-1])
            self.assertAlmostEqual(
                r["final"][k]["nll"], F.cross_entropy(logits.flatten(0, 1), rows[:, 1:].flatten()).item(), places=5
            )
            self.assertEqual(r["final"][k]["correct"], int((logits.argmax(-1) == rows[:, 1:]).sum()))
        self.assertAlmostEqual(
            r["revisit_vs_early"]["delta_nll"], r["final"]["revisit"]["nll"] - r["final"]["early"]["nll"]
        )
        a, b = validation(8200)
        self.assertEqual(len((set(a) | set(b)) - set(np.random.default_rng(671).permutation(8200)[:7808])), 128)

    def test_checked_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            args = SimpleNamespace(output=root, control=root)
            (root / "train.json").write_text("{}", encoding="utf8")
            arm = root / "early"
            arm.mkdir()
            model = Decoder(small_config())
            state = info(args, {}, "early")
            path = arm / "model.pt"
            torch.save(dict(info=state, model=model.state_dict()), path)
            (arm / "train.json").write_text(json.dumps(dict(info=state, sha256=digest(path))), encoding="utf8")
            loaded = load_arm(args, {}, "early", copy.deepcopy(model))
            torch.testing.assert_close(loaded.embedding.weight, model.embedding.weight)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                load_arm(args, {}, "early", model)
