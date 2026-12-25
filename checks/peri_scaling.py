"""Vary width while keeping the token stream, head dimension, depth and training budget fixed."""

import argparse
import hashlib
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture import Config, Decoder
from haru.architecture.peri import PeriDecoder
from haru.domain_adapter import DOMAINS, windows
from haru.profiles import load_profile
from haru.reasoning_io import digest
from haru.runtime import atomic_json

TOKENIZER = Path("runs/haru-v4-screened/tokenizer.json")
RATES = (0.0004, 0.0008, 0.0016)
SEEDS = (411, 412)
PROXY = Config(vocab=8192, width=128, layers=6, heads=4, kv_heads=2, ffn=320, context=128)


def widen(cfg, factor):
    if type(factor) is not int or factor < 1:
        raise ValueError("Use a positive integer width multiplier")
    return replace(
        cfg, width=cfg.width * factor, heads=cfg.heads * factor, kv_heads=cfg.kv_heads * factor, ffn=cfg.ffn * factor
    )


def planned_shapes():
    """Count parameters without allocating weights or claiming training feasibility."""
    start = load_profile("haru_large").config
    result = []
    with torch.device("meta"):
        for factor in (1, 2, 4, 8):
            c = widen(start, factor)
            row = dict(width=c.width, layers=c.layers, heads=c.heads, kv_heads=c.kv_heads, ffn=c.ffn)
            for variant in (Decoder, PeriDecoder):
                model = variant(c, parameter_limit=10_000_000_000)
                row[variant.__name__] = sum(p.numel() for p in model.parameters())
            result.append(row)
    return result


def data(root, tokenizer, steps, seed):
    if steps < 4 or steps % 2:
        raise ValueError("Use an even number of steps, at least four")
    rng = random.Random(seed)
    seen = set()
    valid = {d: windows(root, d, "val", tokenizer, 6, 64, rng, seen) for d in DOMAINS}
    train = torch.stack([windows(root, d, "train", tokenizer, steps // 2, 64, rng, seen) for d in DOMAINS], 1)
    return train.reshape(steps, 2, 65), valid


def loss(model, rows):
    return F.cross_entropy(model(rows[:, :-1]).flatten(0, 1), rows[:, 1:].flatten())


@torch.inference_mode()
def evaluate(model, valid):
    model.eval()
    result = {name: float(loss(model, rows)) for name, rows in valid.items()}
    if not all(map(math.isfinite, result.values())):
        raise ArithmeticError("Nonfinite validation loss")
    return result


def trial(cls, cfg, train, valid, rate, seed):
    torch.manual_seed(seed)
    model = cls(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=rate, betas=(0.9, 0.95), weight_decay=0.1, foreach=False)
    norms = []
    curve = []
    start = time.perf_counter()
    for step, rows in enumerate(train, 1):
        model.train()
        opt.param_groups[0]["lr"] = rate * min(step / 4, 1.0)
        opt.zero_grad(set_to_none=True)
        value = loss(model, rows)
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        norms.append(float(norm))
        opt.step()
        if step in (len(train) // 2, len(train)):
            by_domain = evaluate(model, valid)
            curve.append(dict(step=step, by_domain=by_domain, mean=sum(by_domain.values()) / len(by_domain)))
    return dict(
        parameters=sum(p.numel() for p in model.parameters()),
        curve=curve,
        clipped=sum(n > 1.0 for n in norms),
        max_gradient=max(norms),
        seconds=time.perf_counter() - start,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("packed/haru-v3"))
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--follow-up", action="store_true", help="Check higher rates at width 128 and transfer to width 384")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output file")
    torch.set_num_threads(2)
    tok = Tokenizer.from_file(str(TOKENIZER))
    if tok.get_vocab_size() != PROXY.vocab:
        p.error("Wrong tokenizer vocabulary")
    report = dict(
        tokenizer=digest(TOKENIZER),
        targets_per_run=args.steps * 128,
        unit="nats per token",
        shapes_only=planned_shapes(),
        runs=[],
    )
    grid = {1: (0.0032, 0.0064), 3: RATES} if args.follow_up else {1: RATES, 2: RATES}
    for seed in SEEDS:
        train, valid = data(args.root, tok, args.steps, seed)
        streams = hashlib.sha256(b"".join(t.numpy().tobytes() for t in (train, *valid.values()))).hexdigest()
        for factor, rates in grid.items():
            cfg = widen(PROXY, factor)
            for rate in rates:
                for cls in (Decoder, PeriDecoder):
                    row = dict(seed=seed, stream=streams, width=cfg.width, variant=cls.__name__, rate=rate)
                    try:
                        row.update(trial(cls, cfg, train, valid, rate, seed))
                    except (RuntimeError, ArithmeticError) as exc:
                        if "nonfinite" not in str(exc).lower() and "non-finite" not in str(exc).lower():
                            raise
                        row["failure"] = "nonfinite"
                    report["runs"].append(row)
                    atomic_json(args.output, report)
                    print(
                        seed, cfg.width, rate, cls.__name__, row.get("failure") or row["curve"][-1]["mean"], flush=True
                    )


if __name__ == "__main__":
    main()
