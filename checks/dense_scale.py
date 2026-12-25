"""Offline CPU check of the configured dense scales. No optimizer steps or weight writes."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from haru.profiles import PROFILES, load_profile
from haru.reasoning_io import load_base


@torch.inference_mode()
def measure(model, ids):
    # Replay fixed IDs so both paths see the same prefix even for a near tie.
    def replay(cached):
        cache = model.new_cache() if cached else None
        scores = []
        for end in range(128, 144):
            if cached:
                result = cache.step(ids[:, cache.length : end])
            else:
                result = model(ids[:, :end], positions=(slice(None), -1))
            scores.append(result)
        return torch.stack(scores)

    reference, actual = replay(False), replay(True)
    torch.testing.assert_close(actual, reference, atol=5e-5, rtol=1e-5)
    times = {False: [], True: []}
    for i in range(3):
        for cached in (bool(i % 2), not bool(i % 2)):
            start = time.perf_counter()
            replay(cached)
            times[cached].append(time.perf_counter() - start)
    plain, cached = (statistics.median(times[key]) for key in (False, True))

    # Also exercise the final rotary position, independently of the timing sample.
    cache = model.new_cache()
    cache.step(ids[:, :-1])
    last = cache.step(ids[:, -1:])
    full = model(ids, positions=(slice(None), -1))
    torch.testing.assert_close(last, full, atol=5e-5, rtol=1e-5)
    return dict(
        context=ids.size(1),
        cache_bytes=cache.storage.nbytes,
        max_logit_error=float((actual - reference).abs().max()),
        final_position_error=float((last - full).abs().max()),
        top1_agreement=int((actual.argmax(-1) == reference.argmax(-1)).sum()),
        full_seconds=plain,
        cached_seconds=cached,
        speedup=plain / cached,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    args = parser.parse_args()
    if bool(args.base) != bool(args.tokenizer):
        parser.error("Provide both a checkpoint and its tokenizer, or neither")
    torch.set_num_threads(2)
    torch.manual_seed(1337)
    profile = load_profile(args.profile)
    if args.base:
        model, _, binding = load_base(profile, args.base, args.tokenizer)
        source = binding["base_sha256"]
    else:
        model, source = profile.build(), "random"
    ids = torch.randint(2, model.cfg.vocab, (1, model.cfg.context), generator=torch.Generator().manual_seed(42))
    result = measure(model.eval(), ids)
    # Backpropagate on a short sequence to check every matrix without a training run.
    model.train().requires_grad_(True)
    x, y = ids[:, :32], ids[:, 1:33]
    with torch.no_grad():
        full = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
    loss = model.token_losses(x, y, chunk=13).mean()
    torch.testing.assert_close(loss, full)
    loss.backward()
    for name, param in model.named_parameters():
        if param.grad is None or not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Missing or non-finite gradient at {name}")
    result.update(
        profile=args.profile,
        weights=source,
        parameters=sum(p.numel() for p in model.parameters()),
        loss_error=float((loss.detach() - full).abs()),
        torch=str(torch.__version__),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
