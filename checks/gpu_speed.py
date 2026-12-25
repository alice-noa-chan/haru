"""Time real optimizer steps with synthetic tokens and the original batch lengths."""

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from checks.main_story import monitor, schedule, verify
from haru.profiles import load_profile
from haru.runtime import atomic_json
from haru.v4_pilot import parser, read_rows, run, verify_sample

BATCH = 64
BLOCK = 64
STEPS = 4 * BLOCK
PROFILES = ("haru", "haru_large")


def prepare(profile):
    large = profile == "haru_large"
    root = Path("runs/haru-screened" if large else "runs/haru-v4-screened")
    questions = json.loads(
        Path("runs/scale/questions.json" if large else "runs/scale/haru-questions.json").read_bytes()
    )
    args, plan = verify(root, Path("runs/unused-speed-output"), questions, False, profile=profile)
    meta = json.loads((root / "manifest.json").read_bytes())
    rows = read_rows(root, meta, "train")
    order = np.random.default_rng(args.seed).permutation(len(rows))[: args.updates * BATCH]
    lengths = np.empty(len(rows), dtype=np.int32)
    for start in range(0, len(rows), 4096):
        lengths[start : start + 4096] = np.count_nonzero(rows[start : start + 4096, 1:], axis=1)
    batches = lengths[order].reshape(-1, BATCH)
    # Match the distribution of the longest sequence in each production batch.
    ranked = np.argsort(batches.max(1), kind="stable")
    sample = ranked[((np.arange(STEPS) + 0.5) * len(ranked) / STEPS).astype(int)]
    np.random.default_rng(17).shuffle(sample)
    valid = read_rows(root, meta, "valid")[: args.eval_rows]
    return dict(
        train=batches[sample].flatten().tolist(),
        valid=np.count_nonzero(valid[:, 1:], axis=1).tolist(),
        requests=[[len(p), len(a)] for p, a in questions["requests"]],
        prompts=list(map(len, questions["prompts"])),
        full_steps=args.updates,
        full_targets=plan["targets"],
        mean_max=float(batches.max(1).mean()),
        sample_max=float(batches[sample].max(1).mean()),
    )


def synthetic(lengths, vocab, rng):
    sizes = np.asarray(lengths)
    if sizes.ndim != 1 or sizes.dtype.kind not in "iu" or sizes.min() < 1 or sizes.max() > 256:
        raise ValueError("Expected one to 256 targets in each window")
    rows = rng.integers(2, vocab, size=(len(sizes), 257), dtype="<u2")
    rows[np.arange(len(rows)), sizes] = 1
    rows[np.arange(257) > sizes[:, None]] = 0
    return rows


def make_data(root, profile, info):
    vocab = load_profile(profile).config.vocab
    rng = np.random.default_rng(323)
    meta = dict(profile=profile, vocab=vocab, length=256, pad_id=0, synthetic=True)
    for key, count in (("train", BATCH * STEPS), ("valid", 1024)):
        if len(info[key]) != count:
            raise ValueError("Unexpected speed sample size")
        rows = synthetic(info[key], vocab, rng)
        rows.tofile(root / (key + ".bin"))
        meta[key] = dict(windows=count, tokens=sum(info[key]))
    atomic_json(root / "tokenizer.json", dict(synthetic=True, vocab=vocab))
    meta["sha256"] = verify_sample(root, {})
    atomic_json(root / "manifest.json", meta)

    def ids(length):
        return rng.integers(2, vocab, size=length).tolist()

    return dict(
        vocab="synthetic",
        requests=[[ids(p), ids(a)] for p, a in info["requests"]],
        prompts=[ids(n) for n in info["prompts"]],
    )


def summarize(report, info, times):
    cumulative = [x["seconds"] for x in report["history"]] + [report["seconds"]]
    if len(cumulative) != 4 or len(times) != 4:
        raise ValueError("Need four complete blocks")
    segments = np.diff([0, *cumulative])
    overhead = np.diff([0, *times]) - segments
    if not np.isfinite([segments, overhead]).all() or (segments <= 0).any() or (overhead < 0).any():
        raise ValueError("Invalid wall clock sample")
    order = np.random.default_rng(report["seed"]).permutation(STEPS * BATCH)
    counts = np.asarray(info["train"])[order].reshape(4, -1).sum(1)
    if int(counts.sum()) != report["tokens"]:
        raise ValueError("Training target count changed")
    step = float(segments[1:].sum() / (3 * BLOCK))
    check = float(statistics.mean(overhead[1:3]))
    training = step * info["full_steps"]
    total = (
        training
        + float(segments[0] - BLOCK * step)
        + float(overhead[0] + overhead[3])
        + check * ((info["full_steps"] - 1) // 1000 - 1)
    )
    return dict(
        parameters=report["parameters"],
        peak_bytes=report["peak_allocated_bytes"],
        block_seconds=segments.tolist(),
        block_targets=counts.tolist(),
        extra_seconds=overhead.tolist(),
        targets_per_second=float(counts[1:].sum() / segments[1:].sum()),
        seconds_per_step=step,
        full_steps=info["full_steps"],
        full_targets=info["full_targets"],
        projected_training_seconds=training,
        projected_run_seconds=total,
        mean_batch_max=info["mean_max"],
        sampled_batch_max=info["sample_max"],
        data_hash=report["sample_sha256"]["train.bin"],
    )


def measure(root, profile, info):
    questions = make_data(root, profile, info)
    output = root / "timed"
    args = parser().parse_args(schedule(root, output, BATCH * STEPS, profile=profile))
    args.checkpoint_every = BLOCK
    args.warmup = 12
    times = []
    probe = monitor(output, questions)

    def observe(model, step):
        probe(model, step)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    torch.cuda.empty_cache()
    start = time.perf_counter()
    report = run(args, on_checkpoint=observe)
    if report["precision"] != "torch.bfloat16" or report["backend"] != "flash":
        raise ValueError("Expected the production BF16 Flash Attention path")
    return summarize(report, info, times)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lengths", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output is None:
        atomic_json(args.lengths, {name: prepare(name) for name in PROFILES})
        return
    if args.output.exists() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Use one BF16 GPU and a fresh results path")
    info = json.loads(args.lengths.read_bytes())
    results = dict(
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        batch=BATCH,
        steps=STEPS,
        warmup_excluded=BLOCK,
    )
    for name in PROFILES:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            results[name] = measure(Path(tmp), name, info[name])
            atomic_json(args.output, results)
            print(name, results[name]["targets_per_second"], flush=True)


if __name__ == "__main__":
    main()
