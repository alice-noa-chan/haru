import unittest
from copy import deepcopy

from haru.rate_comparison import changes, compare, learning_curve
from haru.v4_target import SAMPLES


class RateTests(unittest.TestCase):
    def setUp(self):
        self.old = dict(
            seed=1337,
            config={},
            sample_sha256={"tokenizer.json": "tok"},
            order_sha256="order",
            parameters=10,
            review_every=0,
            warmup=40,
            muon_lr=0.01,
            batch=64,
            updates=640,
            validation_rows=1024,
            tokens=10485760,
            precision="fp16",
            backend="efficient",
            torch="version",
            initial_nll=9.0,
            lr=0.0008,
            history=[dict(updates=320, nll=5.0)],
            final_nll=4.0,
            model_sha256="old",
        )
        self.new = dict(self.old, lr=0.0012, final_nll=3.99, model_sha256="new")
        self.a = dict(
            settings=dict(requests="id", tokenizer="tok", device="cuda", torch="version", batch_size=16, model="old"),
            limit=None,
            num_fewshot=0,
            context=512,
            n_samples={k: dict(effective=n) for k, n in SAMPLES.items()},
            results={k: {"acc_norm,none": 0.5} for k in SAMPLES},
            outcomes={k: dict(items="same", correct="01" * (n // 2)) for k, n in SAMPLES.items()},
        )
        self.b = deepcopy(self.a)
        self.b["settings"]["model"] = "new"

    def test_matched_steps(self):
        result = compare(self.old, self.new, self.a, self.b, 15.5)
        self.assertAlmostEqual(result["curve"][-1]["delta"], -0.01)
        self.assertEqual(result["questions"]["piqa"]["exact_p"], 1.0)
        self.assertIsNone(result["candidate"]["index"])

    def test_wrong_controls(self):
        for change in (dict(history=[]), dict(order_sha256="bad"), dict(final_nll=float("nan")), dict(lr=0.0008)):
            with self.assertRaises(ValueError):
                learning_curve(self.old, dict(self.new, **change))

    def test_wrong_predictions(self):
        for change in (dict(items="other"), dict(correct="0" * 1838)):
            with self.assertRaises(ValueError):
                b = deepcopy(self.b)
                b["outcomes"]["piqa"].update(change)
                compare(self.old, self.new, self.a, b, 15.5)
        with self.assertRaises(ValueError):
            compare(self.old, self.new, self.b, self.a, 15.5)

    def test_exact_test(self):
        row = changes("0000011", "1111111")
        self.assertEqual((row["fixed"], row["lost"], row["exact_p"]), (5, 0, 0.0625))
        for invalid in ("0", "xx"):
            with self.assertRaises(ValueError):
                changes("00", invalid)
