"""Generate from a jointly trained scratch model with its own stopping rules."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.architecture.reasoning import EFFORTS
from haru.inference import generate
from haru.paired_eval import load_joint
from haru.profiles import load_profile
from haru.reasoning_io import digest


def load_calibrated(folder, tokenizer):
    profile = load_profile("sora")
    report = json.loads((folder / "evaluation.json").read_bytes())
    if not profile.matches_identity(report["product"]) or report["tokenizer"] != digest(tokenizer):
        raise ValueError("Use the original tokenizer and Sora profile")
    path = folder / "rules.pt"
    if report["rules"] != digest(path):
        raise ValueError("Stopping rules changed")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["model"] != report["training"]["sha256"]:
        raise ValueError("Stopping rules belong to a different run")
    model = load_joint(folder, profile, report["training"])
    model.rules.load_state_dict(state["rules"])
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--effort", choices=EFFORTS, default="none")
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if args.adaptive and args.effort == "none":
        p.error("Choose a positive pass budget for adaptive stopping")
    model = load_calibrated(args.run, args.tokenizer).to(args.device)
    tok = Tokenizer.from_file(str(args.tokenizer))
    print(generate(model, tok, args.prompt, args.max_new_tokens, effort=args.effort, adaptive=args.adaptive))


if __name__ == "__main__":
    main()
