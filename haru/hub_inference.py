"""Generate Korean text with the published v4 weights and an optional matched reviewer."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

from haru.architecture.gate_update import GateUpdate
from haru.architecture.reasoning import EFFORTS, ReasoningDecoder
from haru.inference import generate
from haru.profiles import load_profile
from haru.reasoning_io import digest

RELEASE = Path(__file__).with_name("v4_checksums.json")
VARIANTS = ("haru_4", "haru_4_large", "haru_4_student")
REVIEWERS = "haru_4_reasoning"


def checked_file(repo, filename, expected, root=None):
    path = root / repo / filename if root else Path(hf_hub_download(f"alice-noa-chan/{repo}", filename))
    if digest(path) != expected:
        raise ValueError(f"Release checksum mismatch for {repo}/{filename}")
    return path


def load_reviewer(base, path, expected_base, limit):
    with safe_open(path, framework="pt", device="cpu") as tensors:
        if (tensors.metadata() or {}).get("base_sha256") != expected_base:
            raise ValueError("These review weights belong to a different base")
        model = ReasoningDecoder(base, parameter_limit=limit)
        expected = {f"hunsu.{key}" for key in model.hunsu.state_dict()} | {"phase"}
        if set(tensors.keys()) != expected:
            raise ValueError("Incomplete or unexpected review tensors")
        model.hunsu.load_state_dict({k: tensors.get_tensor("hunsu." + k) for k in model.hunsu.state_dict()})
        phase = tensors.get_tensor("phase")
        if phase.shape != model.phase.shape:
            raise ValueError("Wrong review phase dimensions")
        with torch.no_grad():
            model.phase.copy_(phase)
    return model.eval().requires_grad_(False)


def load_release(name, *, reviewed=False, root=None):
    """Load only data files from the Hub. Use this checkout for the decoder code."""
    if name not in VARIANTS:
        raise ValueError("Unknown Haru v4 release")
    hashes = json.loads(RELEASE.read_bytes())[name]
    path = checked_file(name, "model.safetensors", hashes["weights"], root)
    tokenizer = checked_file(name, "tokenizer.json", hashes["tokenizer"], root)
    large = name == "haru_4_large"
    profile = load_profile("haru_large" if large else "haru")
    base = profile.build()
    if large:
        base.blocks[-1].gate_update = GateUpdate(base.cfg, "channel")
    base.load_state_dict(load_file(path), strict=True, assign=True)
    base.eval().requires_grad_(False)
    if reviewed:
        review = checked_file(REVIEWERS, name + ".safetensors", hashes["review"], root)
        base = load_reviewer(base, review, hashes["weights"], profile.parameter_limit)
    return base, Tokenizer.from_file(str(tokenizer))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=VARIANTS, default="haru_4")
    parser.add_argument("--effort", choices=EFFORTS, default="none")
    parser.add_argument("--prompt", required=True)
    parser.add_argument(
        "--local-dir", type=Path, help="Read the extracted release folders here without contacting the Hub"
    )
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    reviewed = args.effort != "none"
    model, tokenizer = load_release(args.model, reviewed=reviewed, root=args.local_dir)
    if len(tokenizer.encode(args.prompt).ids) + args.max_new_tokens - 1 > model.cfg.context:
        parser.error("Shorten the input or generation length to fit the context")
    options = {"effort": args.effort} if reviewed else {}
    print(generate(model.to(args.device), tokenizer, args.prompt, args.max_new_tokens, **options))


if __name__ == "__main__":
    main()
