"""Fit a residual output layer on frozen Haru states from several Korean domains."""

import argparse
import hashlib
import json
import math
import random
from itertools import islice
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F

from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json

DOMAINS = ("story", "textbooks", "wiki", "web")


class DomainAdapter(nn.Module):
    """Correct the last normalized state before projection through the tied vocabulary."""

    def __init__(self, width, *, gated=False):
        super().__init__()
        self.down = nn.Linear(width, 32)
        self.up = nn.Linear(32, width)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.gate = make_gate(width) if gated else None

    def forward(self, hidden):
        delta = self.up(F.silu(self.down(hidden)))
        if self.gate is not None:
            delta = self.gate(hidden).sigmoid() * delta
        return hidden + delta


def make_gate(width):
    return nn.Sequential(nn.Linear(width, 16), nn.SiLU(), nn.Linear(16, 1))


def fit_gate(hidden, general, seed):
    """Predict how much correction each causal state needs."""
    if general.shape != hidden.shape[:1] or general.dtype != torch.bool or not general.any() or general.all():
        raise ValueError("Provide both story and general window labels")
    states = hidden.flatten(0, 1)
    targets = general[:, None].expand(hidden.shape[:2]).flatten().float()
    balance = targets.mean()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        gate = make_gate(hidden.size(-1))
        opt = torch.optim.AdamW(gate.parameters(), lr=0.004)
        for _ in range(4):
            for index in torch.randperm(len(states)).split(256):
                scores = gate(states[index]).squeeze(-1)
                target = targets[index]
                weights = torch.where(target.bool(), 1 - balance, balance)
                loss = F.binary_cross_entropy_with_logits(scores, target, weight=weights)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
    return gate.eval()


def attach_adapter(base, path, binding):
    """Install a matched readout on a fresh CPU decoder before moving it to a device."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["binding"] != binding or saved["format"] not in ("domain-v1", "domain-gated-v1"):
        raise ValueError("Use the matching decoder, tokenizer and domain adapter format")
    if not isinstance(base.norm, nn.RMSNorm):
        raise ValueError("Attach a domain adapter only once")
    adapter = DomainAdapter(base.cfg.width, gated=saved["format"] == "domain-gated-v1")
    adapter.load_state_dict(saved["adapter"])
    if not all(torch.isfinite(p).all() for p in adapter.parameters()):
        raise ValueError("Nonfinite domain adapter weights")
    base.norm = nn.Sequential(base.norm, adapter.requires_grad_(False))
    return base.eval()


def windows(root, domain, split, tokenizer, count, length, rng, seen):
    """Draw at most one window per document from a bounded local sample."""
    rows = []
    with (root / f"{domain}.{split}.jsonl").open(encoding="utf-8") as stream:
        pool = list(islice(stream, 2048))
    rng.shuffle(pool)
    for line in pool:
        doc = json.loads(line)
        if doc["split"] != split:
            raise ValueError("Mislabeled data split")
        text = doc["text"].strip()
        fingerprint = hashlib.sha256(text.encode()).digest()
        if fingerprint in seen:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) <= length or min(ids) < 2:
            continue
        start = rng.randrange(len(ids) - length)
        row = tuple(ids[start : start + length + 1])
        if row in seen:
            continue
        seen.update([fingerprint, row])
        rows.append(row)
        if len(rows) == count:
            return torch.tensor(rows)
    raise ValueError(f"Too few unique {domain} {split} windows")


@torch.no_grad()
def encode(model, rows):
    hidden = []
    for batch in rows.split(8):
        hidden.append(model.norm(model.dense_states(batch[:, :-1])))
    return torch.cat(hidden), rows[:, 1:]


@torch.no_grad()
def evaluate(encoded, weight, adapter=None):
    """Measure paired log losses on exactly the same validation positions."""
    hidden, labels = encoded
    losses = []
    for h, y in zip(hidden.split(4), labels.split(4), strict=True):
        if adapter is not None:
            h = adapter(h)
        logits = F.linear(h, weight).flatten(0, 1)
        losses.append(F.cross_entropy(logits, y.flatten(), reduction="none").reshape_as(y).mean(1))
    return torch.cat(losses) / math.log(2)


def fit(encoded, weight, epochs, seed):
    if epochs < 1 or weight.requires_grad:
        raise ValueError("Use a frozen projection and positive epochs")
    hidden, labels = encoded
    hidden, labels = hidden.flatten(0, 1), labels.flatten()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        adapter = DomainAdapter(weight.size(1))
        opt = torch.optim.AdamW(adapter.parameters(), lr=0.004)
        for _ in range(epochs):
            for index in torch.randperm(len(labels)).split(256):
                logits = F.linear(adapter(hidden[index]), weight)
                loss = F.cross_entropy(logits, labels[index])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
    return adapter.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("packed/haru-v3"))
    parser.add_argument("--base", type=Path, default=Path("runs/haru_large-main/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/haru-screened/tokenizer.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=351)
    parser.add_argument("--train", type=int, default=64)
    parser.add_argument("--val", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--gated", action="store_true", help="Learn when to retain the original story output")
    args = parser.parse_args()
    if args.output.exists() or min(args.train, args.val, args.epochs) < 1:
        parser.error("Use a new output directory and positive sample sizes and epochs")
    torch.set_num_threads(2)
    model, _, binding = load_base(load_profile("haru_large"), args.base, args.tokenizer)
    model.eval()
    weight = model.embedding.weight
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rng, seen = random.Random(args.seed), set()
    length = 64
    report = dict(
        seed=args.seed,
        length=length,
        train_per_domain=args.train,
        val_per_domain=args.val,
        epochs=args.epochs,
        base=binding["base_sha256"],
        tokenizer=binding["tokenizer_sha256"],
        domains={},
    )
    validation, train = {}, []
    for domain in DOMAINS:
        rows = windows(args.root, domain, "val", tokenizer, args.val, length, rng, seen)
        codes = encode(model, rows)
        before = evaluate(codes, weight)
        validation[domain] = codes, before
        print(domain, "before", before.mean().item(), flush=True)
    for domain in DOMAINS:
        train.append(windows(args.root, domain, "train", tokenizer, args.train, length, rng, seen))
    print("Encoding training windows", flush=True)
    encoded = encode(model, torch.cat(train))
    print("Training the adapter", flush=True)
    adapter = fit(encoded, weight, args.epochs, args.seed)
    if args.gated:
        general = torch.tensor([d != "story" for d in DOMAINS for _ in range(args.train)])
        adapter.gate = fit_gate(encoded[0], general, args.seed)
    report["gated"] = args.gated
    report["parameters"] = sum(p.numel() for p in adapter.parameters())
    for domain, (codes, before) in validation.items():
        after = evaluate(codes, weight, adapter)
        if not torch.isfinite(after).all():
            raise ValueError("Nonfinite adapted loss")
        result = dict(
            base_bpt=before.mean().item(), adapted_bpt=after.mean().item(), improved=int((after < before).sum())
        )
        report["domains"][domain] = result
        print(domain, result, flush=True)
    args.output.mkdir(parents=True)
    path = args.output / "adapter.pt"
    version = "domain-gated-v1" if args.gated else "domain-v1"
    torch.save(dict(format=version, binding=binding, adapter=adapter.state_dict()), path)
    report["adapter"] = digest(path)
    atomic_json(args.output / "metrics.json", report)


if __name__ == "__main__":
    main()
