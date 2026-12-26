import unittest

import torch

from haru.architecture import Decoder
from haru.architecture.recurrence import ContextReview, observe
from haru.context_public import score_batch
from tests.test_reasoning import small_config


class PublicTests(unittest.TestCase):
    def test_prompt_boundary_is_per_option(self):
        torch.manual_seed(12)
        base = Decoder(small_config()).eval()
        head = ContextReview("both").eval()
        with torch.no_grad():
            head.score[-1].bias.fill_(3)
        inputs = [([1, 2, 3, 2, 3, 2], 1), ([1, 2, 3, 2, 3, 2], 4)]
        scores, _ = score_batch(base, {"both": head}, inputs, prompt_only=True)
        torch.testing.assert_close(scores["both"][0][0], scores["dense"][0][0])
        self.assertNotEqual(scores["both"][0][1], scores["dense"][0][1])
        for i, (tokens, start) in enumerate(inputs):
            total = 0
            for pos in range(start, len(tokens)):
                seen, _ = observe(base, torch.tensor([tokens[:pos]]), (slice(None), -1))
                total += float(head(seen.before(start))[0, tokens[pos]].detach().log())
            self.assertAlmostEqual(total, scores["both"][0][i].item(), places=5)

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
