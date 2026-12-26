import unittest

import torch

from haru.architecture import Decoder
from haru.schedule_trial import optimizers
from haru.switch_check import restore, trial
from tests.test_reasoning import small_config


class CheckTest(unittest.TestCase):
    def test_control_and_switch(self):
        base = Decoder(small_config())
        opts = optimizers(base, None, 0.0012, 0.01)
        state = dict(model=base.state_dict(), optimizers=[o.state_dict() for o in opts])
        model = Decoder(small_config())
        loaded = restore(model, state, 0.0008)
        self.assertEqual([o.param_groups[0]["lr"] for o in loaded], [0.01, 0.0008])
        train = torch.randint(0, 32, (4, 5, 9))
        valid = torch.randint(0, 32, (3, 9))
        data = trial(model, state, train, valid, 0.0008)
        self.assertEqual(list(data), ["1", "2", "4"])
        self.assertEqual(len(data["4"]["rows"]), 3)
