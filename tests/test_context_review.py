import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.recurrence import SOURCES, ContextReview, observe, target_probability
from tests.test_reasoning import small_config


class ContextTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.base = Decoder(small_config()).eval()
        self.ids = torch.tensor([[1, 2, 3, 1, 2, 3, 4, 5], [2, 4, 1, 2, 4, 2, 2, 1]])

    def test_probabilities_and_training_agree(self):
        seen, _ = observe(self.base, self.ids)
        target = self.ids.flatten()
        for source in SOURCES:
            review = ContextReview(source)
            p = review(seen)
            torch.testing.assert_close(p.sum(1), torch.ones(len(p)))
            q = target_probability(seen, review.weights(seen), target)
            torch.testing.assert_close(q, p.gather(1, target[:, None]).flatten())
        loss = -q.log().mean()
        loss.backward()
        self.assertGreater(review.score[0].weight.grad.abs().sum(), 0)

    def test_no_future_or_self_copy(self):
        head = ContextReview("both")
        seen, _ = observe(self.base, self.ids)
        full = head(seen).view(2, 8, -1)
        for k in (1, 3, 6, 8):
            prefix, shape = observe(self.base, self.ids[:, :k], (slice(None), -1))
            torch.testing.assert_close(head(prefix).view(shape), full[:, k - 1])
            self.assertEqual(shape, (2, 32))
        torch.testing.assert_close(full[:, 0], self.base(self.ids)[:, 0].softmax(-1))
        self.assertTrue((head.weights(seen)[:, 1:][~seen.visible] == 0).all())

    def test_repeated_suffix_and_selected_rows(self):
        pos = (torch.tensor([0, 1]), torch.tensor([4, 5]))
        seen, _ = observe(self.base, self.ids, pos)
        torch.testing.assert_close(seen.draft, self.base(self.ids)[pos].log_softmax(-1))
        self.assertEqual(seen.features[0, 1, 4:8].tolist(), [1, 1, 0, 0])
        self.assertEqual(seen.tokens[0, 1], 3)
        with self.assertRaises(ValueError):
            ContextReview("unknown")
