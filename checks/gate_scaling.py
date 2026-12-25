"""Compare matched final-layer attention updates on the same Korean passages at two scales."""

import argparse
import hashlib
import json
import math
import random
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from checks.haru_family import Codec
from checks.screen_stories import reasons
from haru.architecture.gate_update import GateUpdate
from haru.domain_adapter import DOMAINS
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json

MODELS = ("haru", "haru_large")
SPLITS = {"train": 32, "val": 12, "test": 20}


class Batch(NamedTuple):
    states: torch.Tensor
    labels: torch.Tensor
    characters: int


def sample(root, codecs, seed):
    rng = random.Random(seed)
    seen = set()
    panels = {}
    for split, count in SPLITS.items():
        panels[split] = {}
        for domain in DOMAINS:
            with (root / f"{domain}.{split}.jsonl").open(encoding="utf-8") as stream:
                lines = list(islice(stream, 2048))
            rng.shuffle(lines)
            group = []
            for line in lines:
                record = json.loads(line)
                if record["split"] != split:
                    raise ValueError("Data split mismatch")
                text = " ".join(record["text"].split())
                prefix = text.partition(" ")[0]
                passage = text[: len(prefix) + 64]
                if len(prefix) > 20 or len(passage) != len(prefix) + 64 or passage in seen or any(reasons(passage, ())):
                    continue
                try:
                    for codec in codecs:
                        ids, _ = codec.split(prefix, passage)
                        if min(ids) < 2:
                            raise ValueError("Unexpected special token")
                except ValueError:
                    continue
                group.append(passage)
                seen.add(passage)
                if len(group) == count:
                    break
            if len(group) != count:
                raise ValueError(f"Too few eligible passages in {domain} {split}")
            panels[split][domain] = group
    return panels


@torch.no_grad()
def encode(base, codec, texts):
    """Only the final block changes. Cache its input without keeping a gradient graph."""
    cases = [codec.split(t.partition(" ")[0], t) for t in texts]
    cases.sort(key=lambda case: len(case[0]))
    batches = []
    for start in range(0, len(cases), 4):
        group = cases[start : start + 4]
        ids = pad_sequence([torch.tensor(row) for row, _ in group], batch_first=True)
        targets = ids[:, 1:].clone()
        for label, (row, offset) in zip(targets, group, strict=True):
            label[: offset - 1] = -100
            label[len(row) - 1 :] = -100
        hidden, rope = base.embed(ids[:, :-1])
        for block in base.blocks[:-1]:
            hidden = block(hidden, rope)
        batches.append(Batch(hidden, targets, 64 * len(group)))
    return batches


def loss(base, batch):
    hidden, labels, _ = batch
    n = hidden.size(1)
    updated = base.blocks[-1](hidden, (base.cos[:n], base.sin[:n]))
    keep = labels != -100
    logits = F.linear(base.norm(updated[keep]), base.embedding.weight)
    return F.cross_entropy(logits, labels[keep], reduction="sum")


@torch.inference_mode()
def measure(base, data):
    values = {}
    for domain, batches in data.items():
        bits = sum(float(loss(base, batch)) for batch in batches) / math.log(2)
        values[domain] = bits / sum(b.characters for b in batches)
        if not math.isfinite(values[domain]):
            raise ValueError("Nonfinite held-out loss")
    return values


def fit(base, data, kind, seed, epochs):
    if any(p.requires_grad for p in base.parameters()) or epochs < 1:
        raise ValueError("Use a frozen base and positive epoch count")
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        gate = GateUpdate(base.cfg, kind)
    base.blocks[-1].gate_update = gate
    opt = torch.optim.AdamW(gate.parameters(), lr=0.003)
    batches = [b for group in data.values() for b in group]
    for _ in range(epochs):
        rng.shuffle(batches)
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            value = loss(base, batch) / (batch.labels != -100).sum()
            value.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
    return gate.eval().requires_grad_(False)


def run_model(name, codec, panels, args):
    profile = load_profile(name)
    base, _, binding = load_base(profile, Path("runs") / (name + "-main") / "best.pt", codec.path)
    base.eval()
    print("Encoding", name, flush=True)
    data = {
        split: {domain: encode(base, codec, texts) for domain, texts in groups.items()}
        for split, groups in panels.items()
    }
    record = dict(
        base=binding["base_sha256"],
        tokenizer=binding["tokenizer_sha256"],
        base_parameters=sum(p.numel() for p in base.parameters()),
        train_targets=sum(int((b.labels != -100).sum()) for g in data["train"].values() for b in g),
    )
    for kind in ("base", "head", "channel"):
        entry = {}
        if kind != "base":
            base.blocks[-1].gate_update = None
            gate = fit(base, data["train"], kind, args.seed, args.epochs)
            entry["added_parameters"] = sum(p.numel() for p in gate.parameters())
            if record["base_parameters"] + entry["added_parameters"] >= profile.parameter_limit:
                raise ValueError("Profile parameter limit exceeded")
            path = args.output / f"{name}-{kind}.pt"
            torch.save(dict(format="last-gate-v1", binding=binding, kind=kind, weights=gate.state_dict()), path)
            entry["sha256"] = digest(path)
        for split in ("val", "test"):
            entry[split] = measure(base, data[split])
        record[kind + "_scores"] = entry
        print(name, kind, entry["test"], flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("packed/haru-v3"))
    parser.add_argument("--seed", type=int, default=916)
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1:
        parser.error("Choose a fresh output directory and a positive training duration")
    torch.set_num_threads(3)
    codecs = {name: Codec(name) for name in MODELS}
    panels = sample(args.root, list(codecs.values()), args.seed)
    report = dict(
        seed=args.seed,
        epochs=args.epochs,
        per_domain=SPLITS,
        unit="bits per character",
        panel_sha256=hashlib.sha256(json.dumps(panels, ensure_ascii=False).encode()).hexdigest(),
        models={},
    )
    args.output.mkdir(parents=True)
    for name, codec in codecs.items():
        report["models"][name] = run_model(name, codec, panels, args)
        atomic_json(args.output / "metrics.json", report)


if __name__ == "__main__":
    main()
