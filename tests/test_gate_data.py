import unittest

from haru.gate_data import synthetic_sets


class GateDataTests(unittest.TestCase):
    def test_no_prompt_overlap_and_balanced_interventions(self):
        sets = synthetic_sets()
        seen = set()
        for key, rows in sets.items():
            prompts = {row.prompt for row in rows}
            self.assertEqual(len(prompts), len(rows), key)
            self.assertFalse(prompts & seen, key)
            seen.update(prompts)
        for clean, noise, update, swap in zip(*(sets[k] for k in ("clean", "noise", "update", "swap")), strict=True):
            self.assertEqual(clean[1:], noise[1:])
            self.assertEqual(clean.answer, update.alternative)
            self.assertEqual(update[1:], swap[1:])
            self.assertNotEqual(clean.answer, swap.answer)
            self.assertIn("instead", update.prompt)
