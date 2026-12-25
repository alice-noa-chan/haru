import unittest

from checks.gpu_package import CODE, EXPECTED, validate


class PackageTests(unittest.TestCase):
    def test_larger_or_modified_data_is_refused(self):
        meta = dict(pilot=True, profile="haru-100m", sha256=EXPECTED, train=dict(windows=8192), valid=dict(windows=512))
        validate(meta)
        for change in [dict(pilot=False), dict(train=dict(windows=8193)), dict(sha256={})]:
            with self.assertRaises(ValueError):
                validate(dict(meta, **change))
        self.assertTrue(all(name.startswith(("haru/", "configs/")) for name in CODE))
