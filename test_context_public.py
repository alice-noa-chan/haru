import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.recurrence import ContextReview, observe
from haru.context_public import score_batch
from test_reasoning import small_config


class PublicTests(unittest.TestCase):
    def test_uneven_answers_match_prefix_by_prefix(self):
        torch.manual_seed(342)
        base = Decoder(small_config()).eval()
        head = ContextReview("both").eval()
        inputs = [([1, 3, 4, 3, 4, 5], 3), ([2, 3, 2, 3], 3)]
        scores, count = score_batch(base, {"both": head}, inputs)
        self.assertEqual(count, 4)
        for row, (tokens, start) in enumerate(inputs):
            expected = dict.fromkeys(scores, 0.0)
            for pos in range(start, len(tokens)):
                ids = torch.tensor([tokens[:pos]])
                seen, _ = observe(base, ids, (slice(None), -1))
                draft = base(ids)[0, -1].softmax(0)
                reviewed = head(seen)[0]
                for name, p in (("dense", draft), ("both", reviewed), ("quarter", 0.75 * draft + 0.25 * reviewed)):
                    expected[name] += float(p[tokens[pos]].detach().log())
            for name, value in expected.items():
                self.assertAlmostEqual(scores[name][0][row].item(), value, places=5)
