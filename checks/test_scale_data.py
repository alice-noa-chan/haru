import unittest

from checks.scale_data import CONTACT, SOURCES, VOCAB_HASH, batches


class DataTests(unittest.TestCase):
    def setUp(self):
        rows = {}
        for i, name in enumerate(SOURCES):
            rows[name + "_train"] = [[i + 2] * 65] * (8 if not i else 2)
            rows[name + "_val"] = [[i + 5] * 65]
        self.record = dict(steps=2, rows=rows, vocab=VOCAB_HASH)

    def test_only_the_specified_slots_change(self):
        for mix, expected in [("story", [2] * 4), ("books", [2, 2, 2, 3]), ("mixed", [2, 2, 4, 3])]:
            train, valid = batches(self.record, mix)
            self.assertEqual(train[:, :, 0].tolist(), [expected] * 2)
            self.assertEqual(int(valid["rules"][0, 0]), 7)

    def test_screen_and_boundary_check(self):
        for text in ("a@b.net", "010-1234-5678", "https://example.org", "123456 1234567"):
            self.assertRegex(text, CONTACT)
        self.record["rows"]["story_train"][0][10] = 1
        with self.assertRaises(ValueError):
            batches(self.record, "story")
