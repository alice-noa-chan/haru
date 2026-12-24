"""Measure whether an English answer preference flips when one fact changes."""

import argparse
import hashlib
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.runtime import atomic_json
from haru.v4_model import Config, Decoder


def pairs(count, seed):
    rng = random.Random(seed)
    names = "Anna Ben Grace Tom Jade Leo Mary Paul".split()
    colors = "red blue yellow green black white".split()
    places = "desk shelf table bed chair bench".split()
    for _ in range(count):
        a, b = rng.sample(names, 2)
        c, d = rng.sample(colors, 2)
        x, y = rng.sample(places, 2)
        yield (
            "color",
            [f"{a} held a {u} ball. {b} held a {v} ball. The color of {a}'s ball was" for u, v in [(c, d), (d, c)]],
            [c, d],
        )
        yield (
            "place",
            [f"The book was on the {u}. The cup was on the {v}. The book was on the" for u, v in [(x, y), (y, x)]],
            [x, y],
        )
        yield (
            "owner",
            [f"{a} owned a book. {a} {verb} the book to {b}. The owner of the book is" for verb in ("lent", "gave")],
            [a, b],
        )
        yield (
            "state",
            [f"{a} opened a door. {b} {action} the door. The door is now" for action in ("closed", "did not close")],
            ["closed", "open"],
        )
        i = rng.randint(2, 8)
        yield (
            "number",
            [
                f"There were {i} eggs. {a} {action} one egg. The number of eggs is now"
                for action in ("added", "removed")
            ],
            [str(i + 1), str(i - 1)],
        )


def encode_pair(tok, prompts, choices):
    for prompt in prompts:
        start = tok.encode(prompt).ids
        for choice in choices:
            ids = tok.encode(prompt + " " + choice).ids
            if ids[: len(start)] != start or len(ids) == len(start):
                raise ValueError("Tokenization changed the answer boundary")
            yield ids, len(start)


@torch.inference_mode()
def score(model, rows, bypass=None, **options):
    width = max(len(ids) for ids, _ in rows)
    device = next(model.parameters()).device
    tokens = torch.tensor([ids + [0] * (width - len(ids)) for ids, _ in rows], device=device)
    if bypass is not None:
        options["bypass"] = bypass
    logits = model(tokens[:, :-1], **options)
    positions = torch.arange(1, width, device=device)
    low = torch.tensor([start for _, start in rows], device=device)
    high = torch.tensor([len(ids) for ids, _ in rows], device=device)
    mask = (positions >= low[:, None]) & (positions < high[:, None])
    ll = logits[mask].float().log_softmax(-1).gather(1, tokens[:, 1:][mask][:, None]).flatten()
    scores = torch.zeros_like(mask, dtype=torch.float32).masked_scatter(mask, ll).sum(1) / mask.sum(1)
    return scores.reshape(-1, 2, 2).cpu()


def metrics(scores, draft):
    def correct(s):
        return torch.stack([s[:, 0, 0] > s[:, 0, 1], s[:, 1, 1] > s[:, 1, 0]], 1)

    good = correct(scores)
    before = correct(draft)
    return dict(
        pairs=len(good),
        correct=int(good.sum()),
        strict=int(good.all(1).sum()),
        fixes=int((good & ~before).sum()),
        regressions=int((~good & before).sum()),
        ties=int((scores[:, :, 0] == scores[:, :, 1]).sum()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--count", type=int, default=64)
    args = p.parse_args()
    if args.count < 1:
        p.error("Use at least one pair per category")
    weights = torch.load(args.model, map_location="cpu", weights_only=True)
    token_hash = hashlib.sha256(args.tokenizer.read_bytes()).hexdigest()
    expected = weights.get("tokenizer_sha256") or weights.get("identity", {}).get("hashes", {}).get("tokenizer.json")
    if expected and token_hash != expected:
        raise ValueError("Tokenizer differs")
    tok = Tokenizer.from_file(str(args.tokenizer))
    config = weights.get("config") or weights["identity"]["config"]
    model = Decoder(Config(**config))
    model.load_state_dict(weights["model"])
    model.to(args.device).eval()
    by_task = {}
    for task, prompts, choices in pairs(args.count, 4821):
        by_task.setdefault(task, []).extend(encode_pair(tok, prompts, choices))
    result = {}
    for task, rows in by_task.items():

        def predict(bypass):
            return torch.cat([score(model, rows[i : i + 32], bypass) for i in range(0, len(rows), 32)])

        full = predict(False)
        result[task] = metrics(full, predict(True))
    atomic_json(args.output, dict(config=config, seed=4821, results=result))
    print(result)


if __name__ == "__main__":
    main()
