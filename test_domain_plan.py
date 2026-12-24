import unittest

from haru.domain_plan import plans


class DomainPlanTests(unittest.TestCase):
    def test_matched_slots_and_late_pool(self):
        groups = plans(list(range(32)), dict(science=list(range(32, 40)), procedure=list(range(40, 48))))
        for key, order in groups.items():
            self.assertEqual(len(set(order)), 32)
            self.assertEqual(order[0], 0)
            if key != "uniform":
                self.assertEqual(len(set(order) & set(range(32))), 24)
        self.assertEqual(sorted(groups["late"]), sorted(groups["mixed"]))
        self.assertEqual(groups["late"][-8:], [32, 40, 33, 41, 34, 42, 35, 43])

        def changed(k):
            return [i for i, x in enumerate(groups[k]) if x != i]

        self.assertEqual(changed("mixed"), changed("science"))
        self.assertEqual(changed("procedure"), changed("science"))

    def test_no_reuse(self):
        with self.assertRaises(ValueError):
            plans(list(range(10)), dict(science=[10, 11], procedure=[8, 9]))
