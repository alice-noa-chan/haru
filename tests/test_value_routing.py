import unittest
from dataclasses import replace
from itertools import combinations

import torch

from haru.architecture import Decoder
from haru.architecture.candidates import CandidateHead
from haru.architecture.value import ValueReview
from haru.candidate_trial import collect
from haru.value_routing import compare_routes, measure
from haru.value_trial import evaluate
from tests.test_reasoning import small_config


class RoutingTests(unittest.TestCase):
    def test_exact_expectation_with_an_empty_window(self):
        cost = torch.tensor([1.0, 2.0, 6.0, 90.0, 1.0, 2.0, 3.0, 4.0])
        eligible = torch.tensor([True] * 3 + [False] * 5)
        selected = torch.tensor([True] * 2 + [False] * 6)
        result = compare_routes(cost, eligible, selected, 4)
        exhaustive = [float(cost[list(pair)].sum()) / 8 for pair in combinations(range(3), 2)]
        self.assertAlmostEqual(result["random"], sum(exhaustive) / len(exhaustive))
        self.assertAlmostEqual(result["routed"], 3 / 8)
        with self.assertRaises(ValueError):
            compare_routes(cost, eligible, ~selected, 4)

    @torch.no_grad()
    def test_routed_changes_match_actual_stopping(self):
        torch.manual_seed(15)
        base = Decoder(replace(small_config(), layers=11)).eval()
        data = collect(base, torch.randint(0, 32, (4, 12)))
        review = ValueReview(CandidateHead("combined"))
        review.head.edit[-1].weight.normal_()
        for depth, rule in review.rules.items():
            rule.weights.bias.copy_(torch.tensor([float(depth), float(depth) * 1.5]))
            rule.weights.weight[1, 0] = -6
        actual = evaluate(review, data, 1, 11)["results"]
        routes = measure(review, data, 11)
        for depth, prev, key in (("2", "low", "medium"), ("4", "medium", "high"), ("8", "high", "xhigh")):
            row = routes[depth]
            self.assertAlmostEqual(row["routed"], actual[key]["nll"] - actual[prev]["nll"])
            self.assertEqual(row["selected"], actual[key]["passes"][depth])
            self.assertEqual(row["fixes"] - row["lost"], actual[key]["correct"] - actual[prev]["correct"])
