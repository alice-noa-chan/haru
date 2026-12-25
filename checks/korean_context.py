"""Check a full context from one Korean document without fitting the decoder."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from tokenizers import Tokenizer

from checks.story_overlap import PromptIndex, evaluation_prompts, normalized
from haru.profiles import STORY_PROFILES, load_profile, verify_profile_data
from haru.runtime import atomic_json
from haru.v4_pilot import parser as pilot_parser
from haru.v4_pilot import run, verify_sample


def prefix(path, split, tokenizer, length, prompts, excluded=None):
    """Keep one contiguous input and its real next tokens, without an artificial EOS."""
    with path.open("rb") as stream:
        for line, data in enumerate(stream, 1):
            row = json.loads(data)
            if row["source"] != "textbooks" or row["split"] != split:
                raise ValueError("Unexpected textbook split")
            text = row["text"].strip()
            if not text or "<pad>" in text or "<eos>" in text or prompts.matches(normalized(text)):
                continue
            tokens = tokenizer.encode(text).ids[: length + 1]
            if len(tokens) == length + 1 and tokens != excluded:
                return tokens, dict(line=line, record_sha256=hashlib.sha256(data).hexdigest())
    raise ValueError("No distinct document fills the context")


def check(args):
    profile = load_profile(args.profile)
    length = profile.config.context
    sample = json.loads((args.pilot / "manifest.json").read_bytes())
    verify_profile_data(profile, sample, verify_sample(args.pilot, sample))
    prompts = PromptIndex({normalized(t) for t in evaluation_prompts()})
    with TemporaryDirectory() as folder:
        root = Path(folder)
        path = root / "tokenizer.json"
        path.write_bytes((args.pilot / "tokenizer.json").read_bytes())
        tokenizer = Tokenizer.from_file(str(path))
        if tokenizer.get_vocab_size() != profile.config.vocab or tokenizer.token_to_id("<pad>") != 0:
            raise ValueError("Check the pilot vocabulary")
        meta = dict(profile=profile.key, length=length, vocab=profile.config.vocab, pad_id=0)
        sources = {}
        tokens = None
        for split, name in (("val", "valid"), ("train", "train")):
            tokens, sources[name] = prefix(
                args.source / f"textbooks.{split}.jsonl", split, tokenizer, length, prompts, tokens
            )
            np.asarray(tokens, dtype="<u2").tofile(root / f"{name}.bin")
            meta[name] = dict(windows=1, tokens=length)
        meta["sha256"] = verify_sample(root, {})
        if meta["sha256"]["tokenizer.json"] != sample["sha256"]["tokenizer.json"]:
            raise ValueError("Pilot tokenizer changed during the check")
        atomic_json(root / "manifest.json", meta)
        flags = [
            "--profile",
            profile.key,
            "--data",
            str(root),
            "--output",
            str(root / "unused"),
            "--device",
            args.device,
            "--backend",
            args.backend,
            "--check-only",
            "--batch",
            "1",
            "--updates",
            "1",
            "--eval-rows",
            "1",
            "--microbatch",
            "1",
            "--loss-chunk",
            "64",
            "--checkpoint-blocks",
            "--muon-lr",
            "0.01",
        ]
        result = run(pilot_parser().parse_args(flags))
        if result["optimizer_steps"] or result["checked_targets"] != length or (root / "unused").exists():
            raise RuntimeError("Expected a full context check with no training files")
        return dict(source="textbooks", records=sources, check=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("packed/haru-v3"))
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--profile", choices=STORY_PROFILES, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--backend", choices=("auto", "cpu-flash", "math", "flash", "efficient"), default="auto")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh report path")
    report = check(args)
    atomic_json(args.output, report)
    print(report["check"]["checked_targets"], report["check"]["gradient_norm"])
