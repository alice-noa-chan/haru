import copy
import unittest
from dataclasses import replace

import torch

from haru.architecture import Decoder
from haru.architecture.auxiliary import ARMS, objective
from haru.aux_train import LOW_WEIGHT, objective_settings, train
from tests.test_reasoning import small_config


class AuxiliaryTrainingTests(unittest.TestCase):
    def test_lower_weight_keeps_the_same_target(self):
        self.assertEqual(objective_settings(LOW_WEIGHT), ("early", 0.001))
        self.assertEqual(objective_settings("early"), ("early", 0.1))
        with self.assertRaises(ValueError):
            objective_settings("unknown")

    def test_training_changes_backbone_from_same_start(self):
        torch.manual_seed(91)
        base = Decoder(replace(small_config(), layers=11)).requires_grad_(False)
        rows = torch.randint(0, 32, (3, 2, 13))
        settings = dict(threads=torch.get_num_threads(), warmup=2, base_lr=0.00005, steps=3)
        first = objective(base, rows[0], "early")[0].item()
        outputs = []
        for arm in ARMS:
            model = copy.deepcopy(base)
            history = train(model, rows, arm, settings, first)
            self.assertEqual(history[0][0], first)
            self.assertEqual(len(history), 3)
            self.assertFalse(torch.equal(model.blocks[10].out.weight, base.blocks[10].out.weight))
            outputs.append(model.blocks[6].out.weight)
        self.assertFalse(torch.equal(outputs[0], outputs[1]))
        self.assertFalse(torch.equal(outputs[0], outputs[2]))
        with self.assertRaises(ValueError):
            train(copy.deepcopy(base), rows, "early", settings, first + 1)
        with self.assertRaises(ValueError):
            train(copy.deepcopy(base), rows[:2], "early", settings, first)
