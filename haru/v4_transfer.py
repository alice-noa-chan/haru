"""Test whether preference training transfers to different names and wording."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.runtime import atomic_json
from haru.v4_model import Config, Decoder
from haru.v4_pilot import read_rows, verify_sample
from haru.v4_relations import encode_pair


def training_pairs(seed):
    rng = random.Random(seed)
    while True:
        a, b = rng.sample("Max Lucy Jane Jack Sara Henry Alex Nora".split(), 2)
        c, d = rng.sample("orange pink gray purple brown silver".split(), 2)
        x, y = rng.sample("box bag drawer cupboard cabinet basket".split(), 2)
        item = rng.choice(["kite", "hat", "toy", "scarf"])
        query = rng.choice([a, b])
        order = [(c, d), (d, c)]
        if query == b:
            order.reverse()
        yield (
            "color",
            [
                f"{a} chose the {u} {item} and {b} chose the {v} one. Which color did {query} choose? Answer:"
                for u, v in order
            ],
            [c, d],
        )
        yield (
            "place",
            [
                f"Inside the {u} was a {item}. Inside the {v} was a pen. Where was the {item}? In the"
                for u, v in [(x, y), (y, x)]
            ],
            [x, y],
        )
        yield (
            "owner",
            [
                f"A {item} belonged to {a}. Then {a} {change} {b}. Who owns the {item} now? Answer:"
                for change in ("loaned it to", "donated it to")
            ],
            [a, b],
        )
        yield (
            "state",
            [
                f"The window started closed. {a} opened it and {b} {event}. Is the window open or closed? Answer:"
                for event in ("shut it", "left it alone")
            ],
            ["closed", "open"],
        )
        i = rng.randint(1, 8)
        yield (
            "number",
            [
                f"{a} had {i} apples and {event} one. How many apples does {a} have? Answer:"
                for event in ("received", "lost")
            ],
            [str(i + 1), str(i - 1)],
        )


def preference_loss(model, rows, device):
    width = max(len(ids) for ids, _ in rows)
    tokens = torch.tensor([ids + [0] * (width - len(ids)) for ids, _ in rows], device=device)
    index = torch.arange(1, width, device=device)
    begin = torch.tensor([start for _, start in rows], device=device)
    end = torch.tensor([len(ids) for ids, _ in rows], device=device)
    mask = (index >= begin[:, None]) & (index < end[:, None])
    logits = model(tokens[:, :-1])
    # Right padding cannot affect earlier causal predictions.
    nll = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].masked_fill(~mask, -100).flatten(), reduction="none")
    scores = -nll.view_as(mask).sum(1) / mask.sum(1)
    pairs = scores.view(-1, 2, 2)
    positive = pairs.diagonal(dim1=1, dim2=2)
    negative = pairs.flip(-1).diagonal(dim1=1, dim2=2)
    return F.softplus(0.5 + negative - positive).mean() - 0.1 * positive.mean()


def experiment(data, checkpoint, output, weight, updates, seed):
    if weight < 0 or not 0 < updates <= 512:
        raise ValueError("Use a nonnegative weight and 1 to 512 updates")
    meta = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    identity = state["identity"]
    if verify_sample(data, meta) != identity["hashes"]:
        raise ValueError("Use the checkpoint's original filtered sample")
    c = Config(**identity["config"])
    model = Decoder(c)
    model.load_state_dict(state["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    output.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(data / "tokenizer.json"))
    sources = training_pairs(seed)
    train = read_rows(data, meta, "train")
    # Continue with unseen replay rows from the parent permutation.
    offset = identity["batch"] * state["completed"]
    order = np.random.default_rng(identity["seed"]).permutation(len(train))[offset : offset + updates * 8]
    if len(order) != updates * 8:
        raise ValueError("Not enough unseen replay rows")
    opt = torch.optim.AdamW(model.parameters(), lr=0.00015, betas=(0.9, 0.95), fused=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda", init_scale=512)
    start = time.perf_counter()
    extra = 0
    for i, indices in enumerate(order.reshape(updates, 8)):
        batch = torch.as_tensor(train[indices].astype(np.int64), device=device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
            if weight:
                rows = []
                for _ in range(10):
                    _, prompts, answers = next(sources)
                    rows.extend(encode_pair(tok, prompts, answers))
                extra += sum(len(ids) - 1 for ids, _ in rows)
                loss = loss + weight * preference_loss(model, rows, device)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    valid = read_rows(data, meta, "valid")[1024:2048]
    model.eval()
    with torch.inference_mode():
        losses = []
        for i in range(0, len(valid), 16):
            batch = torch.as_tensor(valid[i : i + 16].astype(np.int64), device=device)
            losses.append(float(F.cross_entropy(model(batch[:, :-1]).flatten(0, 1), batch[:, 1:].reshape(-1))))
    report = dict(
        weight=weight,
        updates=updates,
        parent_step=state["completed"],
        parent=checkpoint.parent.name,
        replay_tokens=len(order) * meta["length"],
        extra_candidate_tokens=extra,
        seed=seed,
        seconds=seconds,
        replay_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
        validation_nll=float(np.mean(losses)),
    )
    torch.save(
        dict(
            config=identity["config"], model=model.state_dict(), tokenizer_sha256=identity["hashes"]["tokenizer.json"]
        ),
        output / "model.pt",
    )
    atomic_json(output / "transfer.json", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--weight", type=float, required=True)
    p.add_argument("--updates", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    experiment(args.data, args.checkpoint, args.output, args.weight, args.updates, args.seed)
