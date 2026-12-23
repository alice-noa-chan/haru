"""Measure the gap to a chosen leaderboard index using full public task results."""

import argparse
import json
from pathlib import Path

SAMPLES = {"hellaswag": 10042, "arc_easy": 2376, "arc_challenge": 1172, "piqa": 1838}


def gap(report, target, am4=None):
    if not 0 <= target <= 100 or (am4 is not None and not 0 <= am4 <= 100):
        raise ValueError("Use percentages between 0 and 100")
    counts = report.get("n_samples", report.get("n-samples", {}))
    scores = {}
    for name, size in SAMPLES.items():
        if counts.get(name, {}).get("effective") != size:
            raise ValueError(f"Expected {size} items for {name}")
        score = report["results"][name]["acc_norm,none"] * 100
        if not 0 <= score <= 100:
            raise ValueError(f"Invalid normalized accuracy for {name}")
        scores[name] = score
    arc = (scores["arc_easy"] + scores["arc_challenge"]) / 2
    public = (scores["hellaswag"] - 25) / 0.75 + (arc - 25) / 0.75 + (scores["piqa"] - 50) / 0.50
    # The 0.75 weight cancels the 0.75 divisor for chance correction on AM4.
    required = 25 + 3.75 * target - public
    return dict(
        percentages=scores,
        target=target,
        am4_needed_to_tie=required,
        supplied_am4=am4,
        index=None if am4 is None else (public + am4 - 25) / 3.75,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--am4", type=float, help="Only use a measured ArithMark-4 percentage")
    args = parser.parse_args()
    print(json.dumps(gap(json.loads(args.report.read_text(encoding="utf-8")), args.target, args.am4), indent=2))


if __name__ == "__main__":
    main()
