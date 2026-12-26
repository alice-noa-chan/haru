import tempfile
import unittest
from pathlib import Path

import torch

from haru.architecture import Decoder
from haru.architecture.links import LinkDecoder
from haru.link_data import Example, batch
from haru.link_eval import evaluate, metrics
from haru.reasoning_io import load_reader
from tests.test_reasoning import small_config


class LinkEvalTests(unittest.TestCase):
    def test_metrics(self):
        pred = torch.tensor([1, 2, 3, 4])
        gold = torch.tensor([1, 2, 4, 4])
        draft = torch.tensor([2, 1, 4, 3])
        self.assertEqual(metrics(pred, gold, draft), dict(correct=3, strict=1, overrides=4, fixed=3, lost=1))
        self.assertEqual(metrics(pred, torch.full_like(pred, -1), draft), dict(overrides=4))
        with self.assertRaises(ValueError):
            metrics(pred[:3], gold, draft)

    def test_binding_and_forward(self):
        base = Decoder(small_config())
        model = LinkDecoder(base)
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "reader.pt"
            torch.save(dict(binding={"base": "a"}, reader=model.reader.state_dict()), f)
            with self.assertRaises(ValueError):
                load_reader(base, {"base": "b"}, f)
            loaded = load_reader(base, {"base": "a"}, f)
        examples = [Example([1, 2, 3, 4], [], 1, [2]), Example([1, 3, 4], [], 1, [3])]
        ids, last, _, _ = batch(examples)
        pos = (torch.arange(2), last)
        results = evaluate(base, {"route": loaded.reader}, examples)
        for name in ("low", "medium", "high", "xhigh"):
            pred = loaded(ids, positions=pos, effort=name).argmax(-1)
            self.assertEqual(
                results["route-" + name], metrics(pred, torch.tensor([2, 3]), base(ids, positions=pos).argmax(-1))
            )
