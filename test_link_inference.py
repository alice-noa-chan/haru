import argparse
import unittest
from unittest.mock import Mock

from haru.inference import add_review_options, review_options


class InferenceTests(unittest.TestCase):
    def test_compatible_flags(self):
        parser = argparse.ArgumentParser()
        add_review_options(parser)
        args = parser.parse_args(["--effort", "xhigh"])
        args.links = "reader.pt"
        args.profile = "sora"
        self.assertEqual(review_options(parser, args), dict(effort="xhigh"))
        parser.error = Mock(side_effect=ValueError)
        for name, value in [("adaptive", True), ("review", "legacy.pt"), ("profile", "haru"), ("path", "loop")]:
            changed = argparse.Namespace(**{**vars(args), name: value})
            with self.assertRaises(ValueError):
                review_options(parser, changed)
