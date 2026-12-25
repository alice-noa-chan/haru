"""Score an adapted Large model on the exact passages used for the earlier Haru comparison."""

import argparse
import json
from pathlib import Path

import torch

from checks.haru_family import COUNTS, OUT, Codec, evaluate_loaded, paired, panel
from haru.domain_adapter import attach_adapter
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json


def compare(current, previous):
    if (
        current["weights_sha256"] != previous["weights_sha256"]
        or current["tokenizer_sha256"] != previous["tokenizer_sha256"]
    ):
        raise ValueError("Comparison needs the same base and tokenizer")
    result = dict(
        base=current["weights_sha256"],
        tokenizer=current["tokenizer_sha256"],
        parameters=current["parameters"],
        questions=dict(before=previous["questions"], after=current["questions"]),
    )
    for domain in COUNTS:
        old, new = previous[domain], current[domain]
        result[domain] = dict(
            before=old["bpc"], after=new["bpc"], documents=len(old["bits"]), digest=old["digest"], **paired(new, old)
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report directory")
    torch.set_num_threads(4)
    name = "haru_large"
    path = Path("runs/haru_large-main/best.pt")
    base, _, binding = load_base(load_profile(name), path, Codec(name).path)
    model = attach_adapter(base, args.adapter, binding)
    previous = json.loads((OUT / "haru_large.json").read_bytes())
    panels = {domain: panel(domain) for domain in COUNTS}
    print("Scoring", {k: len(v) for k, v in panels.items()}, flush=True)
    current = evaluate_loaded(name, panels, model, path)
    result = compare(current, previous)
    result["adapter"] = current["adapter"] = digest(args.adapter)
    args.output.mkdir(parents=True)
    atomic_json(args.output / "passages.json", current)
    atomic_json(args.output / "summary.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    main()
