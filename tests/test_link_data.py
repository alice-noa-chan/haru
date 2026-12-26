import random
import unittest
from collections import Counter

from haru.link_data import HOPS, Chains, batch, perturb


class Tokens:
    def __init__(self):
        self.index = {}

    def encode(self, text):
        ids = [self.index.setdefault(word, len(self.index) + 1) for word in text.split()]
        return type("Encoding", (), {"ids": ids})

    def get_vocab_size(self):
        return 0


class ChainTests(unittest.TestCase):
    def test_choose_between_two_destinations_from_each_source(self):
        c = Chains(Tokens())
        for n in HOPS:
            a, b = c.cases(n, "choice", 1)
            self.assertEqual(Counter(a.ids), Counter(b.ids))
            self.assertEqual(sum(i != j for i, j in zip(a.ids, b.ids, strict=True)), 2)
            self.assertEqual(a.path[:-1], b.path[:-1])
            self.assertNotEqual(a.path[-1], b.path[-1])
            for case in (a, b):
                edges = {case.ids[j - d]: case.ids[j] for j, d in case.edges}
                self.assertEqual(len(edges), n)
                node = case.ids[-1 - case.query]
                for target in case.path:
                    self.assertEqual(edges[node], target)
                    node = target

    def test_minimal_pair(self):
        c = Chains(Tokens())
        positive = c.cases(4, "bridge", 1)
        negative = c.cases(4, "no_bridge", 1)
        for a, b in zip(positive, negative, strict=True):
            self.assertEqual(sum(x != y for x, y in zip(a.ids, b.ids, strict=True)), 8)
            self.assertEqual(len(a.edges), 8)
            self.assertEqual(b.edges, [])
            self.assertFalse(b.path)

    def test_road_negation(self):
        c = Chains(Tokens())
        for a, b in zip(c.cases(6, "road", 3), c.cases(6, "no_road", 3), strict=True):
            self.assertEqual(a.ids[-a.query - 1 :], b.ids[-b.query - 1 :])
            self.assertEqual(len(a.path), 6)
            self.assertFalse(b.path)
            self.assertFalse(b.edges)

    def test_substitutions_and_negatives(self):
        c = Chains(Tokens())
        original = c.cases(8, "transfer", 1)[0]
        changed = perturb(original, [900], random.Random(1))
        self.assertIn(900, changed.ids)
        self.assertNotIn(900, original.ids)
        for j, d in original.edges:
            for k in (j, j - d, -1 - original.query):
                self.assertEqual(original.ids[k], changed.ids[k])
        for x in c.cases(3, "denied", 2):
            self.assertEqual(x.edges, [])
            self.assertEqual(x.path, [])

    def test_new_wording_preserves_graph(self):
        c = Chains(Tokens())
        c.train = c.test
        left, right = random.Random(8), random.Random(8)
        for hops in (1, 3, 4):
            original = c.pair(left, hops, "train")
            varied = c.pair(right, hops, "train", wording=random.Random(49))
            for a, b in zip(original, varied, strict=True):
                self.assertEqual(a.path, b.path)
                self.assertEqual(
                    [(a.ids[j - k], a.ids[j]) for j, k in a.edges], [(b.ids[j - k], b.ids[j]) for j, k in b.edges]
                )
        self.assertEqual(left.getstate(), right.getstate())
        with self.assertRaises(ValueError):
            list(c.pair(left, 1, "fresh", wording=right))

    def test_questions_and_multisets_match(self):
        c = Chains(Tokens())
        for n in HOPS:
            a, b = c.cases(n, "held", 1)
            self.assertEqual(Counter(a.ids), Counter(b.ids))
            self.assertEqual(a.ids[-a.query - 1 :], b.ids[-b.query - 1 :])
            self.assertNotEqual(a.path[-1], b.path[-1])
            for x in (a, b):
                edges = {x.ids[j - k]: x.ids[j] for j, k in x.edges}
                node = x.ids[-1 - x.query]
                for answer in x.path:
                    node = edges[node]
                    self.assertEqual(node, answer)
                self.assertNotIn(node, edges)
                self.assertEqual(len(x.path), n)

    def test_padding_and_missing_source(self):
        c = Chains(Tokens())
        xs = c.cases(1, "broken", 1) + c.cases(4, "question", 1)
        ids, last, edges, query = batch(xs)
        self.assertEqual(edges[0, -1], -100)
        self.assertEqual(query[0, last[0]], xs[0].query)
        self.assertEqual(ids[0, last[0] + 1], 0)
        self.assertEqual(xs[0].path, [])
        self.assertNotIn(xs[0].ids[-1 - xs[0].query], {xs[0].ids[j - k] for j, k in xs[0].edges})
        with self.assertRaises(ValueError):
            list(c.pair(random.Random(3), 1, "invalid"))
