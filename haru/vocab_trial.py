"""Compare local copying with corrections over the full tied vocabulary."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from haru.architecture.intervention import Decision, Proposal, before_review, distribution
from haru.gate_cache import combine, outcomes
from haru.gate_confirm import ceilings, fit_weak, summarize
from haru.gate_data import english_indices
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic


class VocabReview(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.edit = nn.Sequential(nn.Linear(width, 64, bias=False), nn.SiLU(), nn.Linear(64, width, bias=False))
        nn.init.zeros_(self.edit[-1].weight)

    def forward(self, state, source, embedding):
        delta = 0.35 * self.edit(source).tanh()
        return F.linear(state + delta, embedding)


def states(base, ids):
    hidden, rope = base.embed(ids)
    for i, block in enumerate(base.blocks, 1):
        hidden = block(hidden, rope)
        if i == len(base.blocks) // 2:
            middle = F.rms_norm(hidden, (hidden.size(-1),))
    return base.norm(hidden), middle


@torch.no_grad()
def extract(base, rows):
    batches = []
    for batch in torch.tensor(rows[:, :97].astype(np.int64)).split(8):
        last, middle = states(base, batch[:, :96])
        batches.append((last, middle, batch))
    return tuple(torch.cat(col) for col in zip(*batches, strict=True))


def fit_reader(base, data, source):
    torch.manual_seed(455)
    head = VocabReview(base.cfg.width)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, betas=(0.9, 0.95))
    final, mid, tokens = data
    observations = mid if source == "middle" else final
    for i in range(0, len(final), 2):
        scores = head(final[i : i + 2], observations[i : i + 2], base.embedding.weight)
        loss = F.cross_entropy(scores.flatten(0, 1), tokens[i : i + 2, 1:].flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return head.eval()


def propose(head, state, source, embedding, ids, last, draft):
    prior, old_logp, top, _ = before_review(state, ids, last, draft)
    edit = head(state, source, embedding)
    logp, choice, peak, margin, entropy = distribution(edit)
    difference = logp - old_logp
    visible = torch.arange(ids.size(1), device=ids.device)[None, :] <= last[:, None]
    copy = ((ids == choice[:, None]) & visible).any(1)
    features = (
        peak,
        margin,
        entropy,
        top == choice,
        copy,
        old_logp.gather(1, choice[:, None]).flatten(),
        logp.gather(1, top[:, None]).flatten(),
        difference.amax(1),
        difference.amin(1),
        difference.abs().mean(1),
        difference.square().mean(1),
        -(difference * old_logp.exp()).sum(1),
    )
    return torch.cat((prior, torch.stack(features, 1), state), 1), edit


@torch.no_grad()
def measure(base, heads, data):
    last, middle, rows = data
    results = {name: [] for name in heads}
    absent = []
    for i in range(len(rows)):
        ids = rows[i, :-1].expand(96, -1)
        positions = torch.arange(96)
        target = rows[i, 1:, None]
        absent.append(~((ids == target) & (positions[None, :] <= positions[:, None])).any(1))
        draft = F.linear(last[i], base.embedding.weight)
        for name, head in heads.items():
            if name == "copy":
                features, edit = head(last[i], ids, positions, draft)
            else:
                source = middle[i] if name == "middle" else last[i]
                features, edit = propose(head, last[i], source, base.embedding.weight, ids, positions, draft)
            results[name].append(outcomes(features, draft, edit, target))
    return {key: combine(value) for key, value in results.items()}, torch.cat(absent)


def weak_copy(root, seed, binding, reader_hash, init):
    ckpt = torch.load(root / f"confirm-{seed}" / f"weak-{init}.pt", weights_only=True, map_location="cpu")
    if ckpt["binding"] != binding or ckpt["reader_sha256"] != reader_hash:
        raise ValueError("Wrong weak gate")
    gate = Decision(384)
    gate.load_state_dict(ckpt["gate"])
    return gate.eval(), ckpt["cutoff"]


def run(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    seed = identity["seed"]
    weights = torch.load(args.reader, weights_only=True, map_location="cpu")
    if weights["binding"] != binding:
        raise ValueError("Use the correct reader")
    args.output.mkdir(parents=True, exist_ok=False)
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    indices = english_indices(identity, len(train), len(valid))
    reader_rows = unused_rows(identity, len(train), 5432)[5176:]
    data = extract(base, train[reader_rows])
    heads = {name: fit_reader(base, data, name) for name in ("middle", "last")}
    del data
    print("Fitted both vocabulary readers", flush=True)
    practice, _ = measure(base, heads, extract(base, train[indices["fit"]]))
    cal, _ = measure(base, heads, extract(base, train[indices["calibrate"]]))
    reader_hash = digest(args.reader)
    gates = {}
    for name, head in heads.items():
        saved = {}
        for action in (1, 3):
            gate, cutoff = fit_weak(practice[name], cal[name], 233, action=action)
            gates[name, action] = (gate, cutoff)
            saved[action] = dict(gate=gate.state_dict(), cutoff=cutoff)
        save_atomic(args.output / (name + ".pt"), dict(binding=binding, reader=head.state_dict(), gates=saved))
    del practice, cal
    heads["copy"] = Proposal(weights).eval()
    gates["copy", 1] = weak_copy(args.root, seed, binding, reader_hash, 233)
    held = np.random.default_rng(671).permutation(len(valid))[1408:1664]
    if len(held) != 256:
        raise ValueError("Expected 256 validation rows")
    tests, absent = measure(base, heads, extract(base, valid[held]))
    report = dict(
        binding=binding,
        base_seed=seed,
        reader_sha256=reader_hash,
        reader_training_targets=len(reader_rows) * 96,
        test_targets=len(absent),
        absent_targets=int(absent.sum()),
        results={},
        hindsight_only={},
    )
    for name, batch in tests.items():
        report["hindsight_only"][name] = dict(all=ceilings(batch), absent=ceilings(batch.take(absent)))
        choices = {"dense": 0, "quarter": 1, "full": 3}
        for label, action in choices.items():
            variants = {name + "_" + label: torch.full((len(absent),), action)}
            if (name, action) in gates:
                gate, cutoff = gates[name, action]
                with torch.no_grad():
                    variants[name + "_learned_" + label] = (
                        action * (gate(batch.features).flatten().sigmoid() > cutoff).long()
                    )
            for key, picks in variants.items():
                result = summarize(batch, picks, 96)
                after = batch.top.gather(1, picks[:, None]).flatten()
                result["absent_fixes"] = int((absent & after & ~batch.top[:, 0]).sum())
                result["absent_regressions"] = int((absent & ~after & batch.top[:, 0]).sum())
                report["results"][key] = result
                print(key, round(result["delta_nll"], 6), result["fixes"], result["regressions"], flush=True)
    atomic_json(args.output / "vocab.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "base", "reader", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    run(parser.parse_args())
