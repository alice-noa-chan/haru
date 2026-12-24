import unittest

import torch

from haru.architecture.links import LinkReader
from haru.link_data import Example
from haru.link_train import loss


class TrainTests(unittest.TestCase):
    def test_route_gradient(self):
        reader = LinkReader(32, span=5)
        examples = [Example([1, 2, 2, 3, 1, 8], [(1, 1), (3, 1)], 1, [2, 3]), Example([4, 5, 6], [], 0, [])]
        local = loss(reader, examples, False)
        route = loss(reader, examples, True)
        self.assertGreater(route.item(), local.item())
        (route - local).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in reader.parameters()))
        self.assertGreater(reader.words.weight.grad.abs().sum().item(), 0)
