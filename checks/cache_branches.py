"""Replay divergent continuations and compare their scores and KV storage."""

import argparse
from pathlib import Path

import torch

from haru.profiles import STORY_PROFILES, load_profile
from haru.runtime import atomic_json


@torch.inference_mode()
def measure(model, prefix, tails):
    attempts, steps = tails.shape
    if len(prefix) != 1 or not steps or attempts < 2:
        raise ValueError("Use one prefix and at least two nonempty continuations")
    capacity = prefix.size(1) + steps

    def replay(shared):
        cache = model.new_cache(capacity=capacity if shared else None)
        inputs = prefix if shared else prefix.expand(attempts, -1)
        logits = cache.step(inputs)
        before = cache.storage.nbytes
        if shared:
            cache.branch(attempts)
        scores = [logits.expand(attempts, -1)]
        for index in range(steps):
            scores.append(cache.step(tails[:, index : index + 1]))
        return torch.stack(scores), dict(
            prompt_positions=inputs.numel(),
            before_branch_bytes=before,
            final_cache_bytes=cache.storage.nbytes,
        )

    reference, old = replay(False)
    actual, new = replay(True)
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=5e-5)
    return dict(
        parameters=sum(p.numel() for p in model.parameters()),
        prefix=prefix.size(1),
        attempts=attempts,
        suffix=steps,
        predictions=attempts * (steps + 1),
        top1_agreement=int((actual.argmax(-1) == reference.argmax(-1)).sum()),
        max_absolute_error=float((actual - reference).abs().max()),
        independent=old,
        shared=new,
    )


def run(profile):
    torch.manual_seed(1337)
    model = load_profile(profile).build().eval()
    rng = torch.Generator().manual_seed(42)
    prefix = torch.randint(2, model.cfg.vocab, (1, 128), generator=rng)
    tails = torch.randint(2, model.cfg.vocab, (4, 8), generator=rng)
    return measure(model, prefix, tails)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output path")
    torch.set_num_threads(2)
    results = {key: run(key) for key in STORY_PROFILES}
    print(results)
    atomic_json(
        args.output,
        dict(
            torch=str(torch.__version__),
            weights="random",
            model_seed=1337,
            token_seed=42,
            device="cpu",
            results=results,
        ),
    )
