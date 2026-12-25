"""Run a short, equal-token pilot and evaluate the last update without picking a checkpoint."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from checks.scale_data import MIXES, PROMPTS, TOKENIZER, VOCAB_HASH, batches, digest
from checks.scale_models import build, linear_weights, shapes
from checks.story_quality import evaluate
from haru.context_generation import repeats
from haru.inference import generate_ids
from haru.runtime import atomic_json


def loss(model, rows):
    logits = model(rows[:, :-1])
    return F.cross_entropy(logits.float().flatten(0, 1), rows[:, 1:].flatten())


@torch.inference_mode()
def measure(model, data):
    model.eval()
    scores = {}
    for name, rows in data.items():
        total = sum(float(loss(model, batch)) * len(batch) for batch in rows.split(4))
        if not math.isfinite(total):
            raise ArithmeticError("Nonfinite evaluation loss")
        scores[name] = total / len(rows)
    return scores


def train(model, rows, valid):
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, betas=(0.9, 0.95), weight_decay=0.1, foreach=False)
    monitor = dict(valid, seen=rows[:2].flatten(0, 1))
    history = [dict(step=0, nll=measure(model, monitor))]
    elapsed = 0.0
    norms = []
    for step, batch in enumerate(rows, 1):
        model.train()
        opt.param_groups[0]["lr"] = 8e-4 * min(1, step / 4)
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=rows.is_cuda):
            value = loss(model, batch)
        value.backward()
        norms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)))
        opt.step()
        if rows.is_cuda:
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        if step in {len(rows) // 2, len(rows)}:
            history.append(dict(step=step, nll=measure(model, monitor)))
            print(history[-1], flush=True)
    return dict(history=history, train_seconds=elapsed, max_gradient_norm=max(norms))


@torch.inference_mode()
def writing(model, tokenizer):
    answers = []
    for prompt in PROMPTS:
        ids = generate_ids(model, tokenizer, prompt, 32, use_cache=False)
        tail = ids[len(tokenizer.encode(prompt).ids) :]
        repeated, total = repeats(tail)
        answers.append(dict(continuation=tokenizer.decode(tail), tokens=len(tail), repeated=repeated, four_grams=total))
    return answers


def run(args):
    if args.output.exists() or digest(args.tokenizer) != VOCAB_HASH:
        raise ValueError("Use a fresh output path and the frozen tokenizer")
    record = json.loads(args.data.read_text(encoding="utf-8"))
    rows, valid = batches(record, args.mix)
    torch.manual_seed(record["seed"])
    device = torch.device(args.device)
    model = build(args.model).to(device)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    result = dict(
        model=args.model,
        mix=args.mix,
        seed=record["seed"],
        device=args.device,
        torch=str(torch.__version__),
        data_sha256=digest(args.data),
        targets=rows.size(0) * rows.size(1) * (rows.size(2) - 1),
        parameters=sum(p.numel() for p in model.parameters()),
        linear_weights=linear_weights(model),
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with sdpa_kernel(
        SDPBackend.FLASH_ATTENTION if device.type == "cpu" else [SDPBackend.FLASH_ATTENTION, SDPBackend.MATH]
    ):
        result.update(train(model, rows.to(device), {k: v.to(device) for k, v in valid.items()}))
        if device.type == "cuda":
            result.update(gpu=torch.cuda.get_device_name(), peak_allocated=torch.cuda.max_memory_allocated())
        result["reversals"] = evaluate(model.eval(), tokenizer, 8)["all"]
        result["writing"] = writing(model, tokenizer)
    atomic_json(args.output, result)
    print(args.output, result["train_seconds"], result["reversals"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=shapes(), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    parser.add_argument("--mix", choices=MIXES, default="story")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
