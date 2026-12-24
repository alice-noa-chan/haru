"""Test a middle-layer prefix summary and matched examples of helpful and harmful edits."""

import argparse
import random
from itertools import combinations, permutations
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.architecture.intervention import STATS, Proposal
from haru.binding_data import TEST_NAMES, TEST_PLACES, TRAIN_NAMES, TRAIN_PLACES, Question
from haru.gate_cache import collect
from haru.gate_data import encode_cases, english_indices, synthetic_sets
from haru.gate_trial import TESTS, calibrate, choose, fit, metrics, scores
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, save_atomic

VARIANTS = {"last": (False, False), "context": (True, False), "matched": (False, True), "combined": (True, True)}
BLIND = ("keep", "exchange", "unrelated")


def matched(split):
    train = split == "fit"
    names = TRAIN_NAMES[:8] if train else TRAIN_NAMES[8:]
    pairs = list(permutations(names, 2))
    places = list(combinations(TRAIN_PLACES, 2))
    rng = random.Random(821 if train else 822)
    for i, k in enumerate(rng.sample(range(len(pairs) * len(places)), 80 if train else 24)):
        a, b = pairs[k // len(places)]
        x, y = places[k % len(places)]
        for u, v in ((x, y), (y, x)):
            for who, other, right, wrong in ((a, b, u, v), (b, a, v, u)):
                start = f"Yesterday {a} picked the {u}. Then {b} picked the {v}."
                end = f"The chosen site for {who} was the"
                extra = (
                    (f"{other} went home.", "They traded places."),
                    ("They kept their choices.", "They exchanged their choices."),
                    ("They decided to stay.", "They decided to switch."),
                    ("Both people agreed.", "They swapped places."),
                )[i % 4]
                yield Question(f"{start} {extra[0]} {end}", right, wrong)
                yield Question(f"{start} {extra[1]} {end}", wrong, right)


def blind(kind):
    if kind not in BLIND:
        raise ValueError("Unknown held-out event")
    rng = random.Random(9082)
    roles = list(permutations(TEST_NAMES, 2))
    places = list(combinations(TEST_PLACES, 2))
    for index in rng.sample(range(len(roles) * len(places)), 48):
        a, b = roles[index // len(places)]
        x, y = places[index % len(places)]
        for u, v in ((x, y), (y, x)):
            for person, other, right, wrong in ((a, b, u, v), (b, a, v, u)):
                event = {
                    "keep": "The two stayed where they were.",
                    "exchange": "Each moved to the other person's location.",
                    "unrelated": f"Later {other} called a friend.",
                }[kind]
                prompt = f"At noon {a} was near the {u}. At noon {b} was near the {v}. {event} Now {person} is near the"
                if kind == "exchange":
                    right, wrong = wrong, right
                yield Question(prompt, right, wrong)


def cases():
    items = synthetic_sets()
    for key in ("fit", "calibrate"):
        replacement = list(matched(key))
        items[key + "_matched"] = replacement + items[key][len(replacement) :]
    for key in BLIND:
        items[key] = list(blind(key))
    return items


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    weights = torch.load(args.reader, weights_only=True, map_location="cpu")
    if weights["binding"] != binding:
        raise ValueError("Reader and dense model differ")
    args.output.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    reader = Proposal(weights).eval()
    sets = {}
    for name, indices in english_indices(identity, len(train), len(valid)).items():
        rows = (valid if name == "test" else train)[indices]
        sets["english_" + name] = collect(base, reader, rows, True, with_context=True)
    for name, items in cases().items():
        sets[name] = collect(base, reader, list(encode_cases(tok, items)), with_context=True)
    info = dict(binding=binding, base_seed=identity["seed"], reader_sha256=digest(args.reader))
    save_atomic(args.output / "context.pt", dict(**info, sets={k: dict(v._asdict()) for k, v in sets.items()}))
    report = dict(**info, results={}, calibration={})
    tests = (*TESTS, *BLIND)

    def assess(data, decide):
        return {k: metrics(data[k], decide(data[k]), grouped=k not in ("english_test", "absent")) for k in tests}

    for label, index in (("dense", 0), ("always", 3)):
        report["results"][label] = assess(
            sets, lambda batch: torch.full((len(batch.features),), index, dtype=torch.long)
        )
    for arm, (context, paired) in VARIANTS.items():
        data = (
            sets
            if context
            else {k: v._replace(features=v.features[:, : STATS + base.cfg.width]) for k, v in sets.items()}
        )
        practice = data["fit_matched" if paired else "fit"]
        # Use one common calibration set for all four combinations.
        for seed in (233, 997):
            gate = fit(data["english_fit"], practice, "risk", seed)
            rule = calibrate(gate, data["english_calibrate"], data["calibrate_matched"])
            key = f"{arm}_{seed}"
            save_atomic(
                args.output / (key + ".pt"),
                dict(**info, gate=gate.state_dict(), arm="risk", context=context, cutoff=rule["cutoff"]),
            )
            report["calibration"][key] = rule
            with torch.no_grad():
                result = assess(data, lambda batch: choose(scores(gate(batch.features)), rule["cutoff"]))
            report["results"][key] = result
            print(key, rule["cutoff"], [result[k]["correct"] for k in tests[1:]], flush=True)
    atomic_json(args.output / "context.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "reader", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
