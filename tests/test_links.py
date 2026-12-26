import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.links import LinkDecoder, LinkReader, combine, follow
from tests.test_reasoning import small_config


class LinksTest(unittest.TestCase):
    def test_chain_requires_two_passes(self):
        # 1 points to 2, then 2 points to 3. The last request refers to 1.
        ids = torch.tensor([[1, 2, 2, 3, 1, 7, 3, 4]])
        link = torch.full((1, len(ids[0]), 2), -50.0)
        link[0, :, 0] = 50.0
        link[0, [1, 3, 7]] = torch.tensor([-50.0, 50.0])
        start = link.clone()
        start[0, 5] = torch.tensor([-50.0, 50.0])
        steps = list(follow(ids, torch.tensor([5]), link, start, 10, 8))
        self.assertEqual(steps[0][0].argmax().item(), 2)
        self.assertLess(steps[0][1].sum().item(), 1e-5)
        for _, done in steps[1:]:
            self.assertEqual(done.argmax().item(), 3)
            self.assertAlmostEqual(done.sum().item(), 1.0)
        draft = torch.zeros(1, 10)
        self.assertTrue(torch.equal(combine(draft, steps[0][1]), draft))
        self.assertEqual(combine(draft, steps[-1][1]).argmax().item(), 3)
        draft[0, 0] = 10.0
        self.assertTrue(torch.equal(combine(draft, steps[-1][1] * 0.8), draft))

    def test_token_windows_are_causal_and_differentiable(self):
        torch.manual_seed(3)
        reader = LinkReader(32, span=4)
        ids = torch.randint(1, 32, (4, 11))
        a, b = reader(ids)
        for full, prefix in zip((a, b), reader(ids[:, :7]), strict=True):
            torch.testing.assert_close(full[:, :7], prefix)
        last = torch.tensor([2, 4, 6, 9])
        end = list(follow(ids, last, a, b, 32, 8))[-1][1]
        self.assertTrue((end.sum(-1) <= 1.00001).all())
        end.sum().backward()
        self.assertGreater(reader.words.weight.grad.abs().sum().item(), 0)

    def test_dense_and_selected_positions(self):
        base = Decoder(small_config())
        model = LinkDecoder(base)
        ids = torch.randint(0, 32, (2, 12))
        self.assertTrue(torch.equal(model(ids), base(ids)))
        with torch.no_grad():
            model.reader.local[-1].bias[13] = -80
        full = model(ids, effort="medium")
        for pos in [(slice(None), -1), (torch.tensor([0, 1, 0]), torch.tensor([3, 5, 8]))]:
            torch.testing.assert_close(full[pos], model(ids, positions=pos, effort="medium"))
        torch.testing.assert_close(full[:, :7], model(ids[:, :7], effort="medium"))
        with self.assertRaises(ValueError):
            LinkDecoder(base, parameter_limit=1)
