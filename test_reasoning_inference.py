import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from haru.inference import generate, generation_precision


class GenerationTests(unittest.TestCase):
    @patch("torch.autocast")
    @patch("torch.cuda.get_device_capability")
    def test_cuda_precision_selection(self, capability, autocast):
        for major, dtype in [(7, torch.float16), (8, torch.bfloat16)]:
            capability.return_value = (major, 0)
            generation_precision(torch.device("cuda"))
            autocast.assert_called_with("cuda", dtype=dtype)

    def test_crop_select_last_mask_pad_and_stop_at_eos(self):
        tok = Mock()
        tok.encode.return_value.ids = [3, 4, 5]
        tok.token_to_id.side_effect = {"<pad>": 0, "<eos>": 1}.get
        tok.decode.side_effect = lambda ids: ids
        model = Mock(cfg=SimpleNamespace(context=2))
        model.parameters.return_value = iter([torch.zeros(1)])
        model.side_effect = [torch.tensor([[4.0, 0.0, 2.0]]), torch.tensor([[3.0, 2.0, 1.0]])]
        self.assertEqual(generate(model, tok, "test", 5, effort="medium"), [3, 4, 5, 2])
        self.assertEqual(model.call_count, 2)
        self.assertEqual(model.call_args.args[0].tolist(), [[5, 2]])
        self.assertEqual(model.call_args.kwargs, dict(positions=(slice(None), -1), effort="medium"))
        tok.encode.return_value.ids = []
        with self.assertRaises(ValueError):
            generate(model, tok, "", 2)
