"""Verify the screened Korean training plan. Only --execute may update weights."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from checks.gpu_questions import score
from haru.profiles import load_profile, verify_profile_data
from haru.runtime import atomic_json
from haru.v4_pilot import parser, read_rows, run, verify_sample

HARU_HASHES = {
    "train.bin": "dc49644661dfdfb6c5c20344533c73d061d4558f15b0b1278d5cce8b684b4d14",
    "valid.bin": "c3f2fd6e0d95203d1cb6c83d981cfc9ef8b68f6966ef35c117659dc83cf73de4",
    "tokenizer.json": "d16c339b29e99e9707bba3bedee06a17f860f554189d9ebfcd4f5791bf88fea0",
}
LARGE_HASHES = {
    "train.bin": "73ddef369b860563c8b9a07e34ef67af03ddc70f0ee9b730c8c9487e91b923f9",
    "valid.bin": "1a8d21e6715c2db9149b62e4d21146feafade7de4bd94c26b4a2a1c6a057ceed",
    "tokenizer.json": "2b2decf4f18f6338ad7cbe6206857de52666c852d8f0727a7a2a8ff6556c4d72",
}


def schedule(root, output, windows, resume=False, *, profile="haru"):
    if profile not in ("haru", "haru_large"):
        raise ValueError("Choose haru or haru_large")
    updates = windows // 64
    flags = [
        "--profile",
        profile,
        "--data",
        str(root),
        "--output",
        str(output),
        "--updates",
        str(updates),
        "--batch",
        "64",
        "--microbatch",
        "64",
        "--warmup",
        str(max(1, round(updates * 0.02))),
        "--cosine-end",
        "0.1",
        "--lr",
        "0.0008",
        "--muon-lr",
        "0.01",
        "--seed",
        "1337",
        "--trim-validation",
        "--eval-rows",
        "1024",
        "--monitor-train-rows",
        "256",
        "--checkpoint-every",
        "1000",
    ]
    if resume:
        flags.append("--resume")
    return flags


def verify(root, output, questions, resume, *, profile="haru"):
    meta = json.loads((root / "manifest.json").read_bytes())
    hashes = verify_sample(root, meta)
    product = load_profile(profile)
    verify_profile_data(product, meta, hashes)
    expected = {"haru": HARU_HASHES, "haru_large": LARGE_HASHES}[profile]
    if hashes != expected or meta.get("pilot") is not False or meta["length"] != 256:
        raise ValueError("Expected the screened full Korean pack")
    if (
        questions["vocab"] != hashes["tokenizer.json"]
        or len(questions["requests"]) != 192
        or len(questions["prompts"]) != 4
    ):
        raise ValueError("Wrong evaluation inputs")
    train = read_rows(root, meta, "train")
    valid = read_rows(root, meta, "valid")
    flags = schedule(root, output, len(train), resume, profile=profile)
    args = parser().parse_args(flags)
    order = np.random.default_rng(args.seed).permutation(len(train))
    skipped = order[args.batch * args.updates :]
    targets = sum(int(np.count_nonzero(train[i : i + 4096, 1:])) for i in range(0, len(train), 4096))
    if targets != meta["train"]["tokens"] or np.count_nonzero(valid[:, 1:]) != meta["valid"]["tokens"]:
        raise ValueError("Manifest counts differ from actual labels")
    if output.exists() and not resume:
        raise FileExistsError(output)
    if resume and not (output / "resume.pt").is_file():
        raise ValueError("Cannot resume without a checkpoint")
    return args, dict(
        flags=flags,
        hashes=hashes,
        skipped_rows=len(skipped),
        targets=targets - int(np.count_nonzero(train[skipped, 1:])),
        validation_windows=len(valid),
    )


def monitor(output, questions):
    def check(model, step):
        previous = model.training
        try:
            with sdpa_kernel(SDPBackend.MATH):
                result = score(model.eval(), questions)
            atomic_json(output / f"questions-{step}.json", {str(step): dict(vocab=questions["vocab"], **result)})
        finally:
            model.train(previous)

    return check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", choices=("haru", "haru_large"), default="haru")
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--questions", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--execute", action="store_true")
    options = p.parse_args()
    large = options.profile == "haru_large"
    options.data = options.data or Path("runs/haru-screened" if large else "runs/haru-v4-screened")
    options.output = options.output or Path("runs/haru_large-main" if large else "runs/haru-main")
    options.questions = options.questions or Path(
        "runs/scale/questions.json" if large else "runs/scale/haru-questions.json"
    )
    questions = json.loads(options.questions.read_bytes())
    args, plan = verify(options.data, options.output, questions, options.resume, profile=options.profile)
    print(json.dumps(plan), flush=True)
    if not options.execute:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a CUDA GPU with BF16 support")
    if shutil.disk_usage(options.output.parent).free < 8 * 2**30:
        raise RuntimeError("Allow space for recovery, best weights and temporary copies")
    if not options.resume:
        check = parser().parse_args([*plan["flags"], "--check-only", "--check-longest"])
        print(json.dumps(run(check)), flush=True)
    run(args, on_checkpoint=monitor(options.output, questions))


if __name__ == "__main__":
    main()
