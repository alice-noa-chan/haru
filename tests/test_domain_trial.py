import unittest

import numpy as np

from haru.domain_plan import plans
from haru.domain_trial import validate
from haru.schedule_trial import checksum


class DomainTrialTests(unittest.TestCase):
    def setUp(self):
        rows = np.random.default_rng(3).permutation(10000)
        self.identity = dict(seed=3, order=checksum(rows[:100]), batch=2, updates=50)
        p = rows[5820:].tolist()
        val = np.random.default_rng(671).permutation(3000)[2560:].tolist()
        self.plan = dict(
            seed=3,
            orders=plans(p[:2048], dict(science=p[2048:2432], procedure=p[2432:2816])),
            validation=dict(random=val[:128], science=val[128:192], procedure=val[192:256]),
        )

    def test_reject_reused_train_and_changed_curriculum(self):
        validate(self.plan, self.identity, 10000, 3000)
        self.plan["orders"]["late"][-1] = self.plan["orders"]["late"][0]
        with self.assertRaises(ValueError):
            validate(self.plan, self.identity, 10000, 3000)

    def test_reject_shared_validation(self):
        self.plan["validation"]["science"][0] = self.plan["validation"]["random"][0]
        with self.assertRaises(ValueError):
            validate(self.plan, self.identity, 10000, 3000)
