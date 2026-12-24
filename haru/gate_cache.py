"""Cache frozen predictions and teacher-free supervision for small decision trials."""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.intervention import STRENGTHS, Proposal
from haru.architecture.recall import dense_features
from haru.gate_data import encode_cases, english_indices, synthetic_sets
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.v4_pilot import read_rows, save_atomic


class Examples(NamedTuple):
    features: torch.Tensor
    nll: torch.Tensor
    top: torch.Tensor
    correct: torch.Tensor
    changed: torch.Tensor

    def take(self, index):
        return Examples(*(x[index] for x in self))


def combine(parts):
    return Examples(*(torch.cat(col) for col in zip(*parts, strict=True)))


def outcomes(features, draft, edit, targets):
    gold = targets[:, 0]
    original = draft.argmax(1)
    nll, top, correct, changed = [], [], [], []
    for alpha in STRENGTHS:
        logits = torch.lerp(draft, edit, alpha)
        nll.append(F.cross_entropy(logits, gold, reduction="none"))
        prediction = logits.argmax(1)
        changed.append(prediction != original)
        top.append(prediction == gold)
        if targets.size(1) == 2:
            scores = logits.gather(1, targets)
            correct.append(scores[:, 0] > scores[:, 1])
        else:
            correct.append(top[-1])
    return Examples(features, *(torch.stack(x, dim=1) for x in (nll, top, correct, changed)))


def context_states(base, ids):
    """Use the mean of a middle layer up to each query, including that position."""
    hidden, rope = base.embed(ids)
    middle = len(base.blocks) // 2
    for depth, block in enumerate(base.blocks, 1):
        hidden = block(hidden, rope)
        if depth == middle:
            counts = torch.arange(1, ids.size(1) + 1, device=ids.device)
            context = F.rms_norm(hidden, (hidden.size(-1),)).cumsum(1) / counts[None, :, None]
    return base.norm(hidden), context


@torch.no_grad()
def collect(base, reader, rows, english=False, *, with_context=False):
    results = []
    size = 4 if english else 32
    for start in range(0, len(rows), size):
        group = rows[start : start + size]
        if english:
            data = torch.tensor(group[:, :97].astype(np.int64))
            ids = data[:, :-1]
            r = torch.arange(len(data)).repeat_interleave(96)
            last = torch.arange(96).repeat(len(data))
            targets = data[r, last + 1, None]
        else:
            seq, options = zip(*group, strict=True)
            targets = torch.tensor(options)
            last = torch.tensor([len(x) - 1 for x in seq])
            r = torch.arange(len(seq))
            ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in seq], batch_first=True)
        if with_context:
            hidden, context = context_states(base, ids)
        else:
            hidden = dense_features(base, ids)
        for idx in torch.arange(len(r)).split(128):
            states = hidden[r[idx], last[idx]]
            draft = F.linear(states, base.embedding.weight)
            features, edit = reader(states, ids[r[idx]], last[idx], draft)
            if with_context:
                features = torch.cat((features, context[r[idx], last[idx]]), dim=1)
            results.append(outcomes(features, draft, edit, targets[idx]))
    return combine(results)


def build(args):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    meta = load_sample(profile, args.data, identity)
    weights = torch.load(args.reader, weights_only=True, map_location="cpu")
    if weights["binding"] != binding:
        raise ValueError("Reader and dense model must have the same identity")
    reader = Proposal(weights).eval()
    base.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    train = read_rows(args.data, meta, "train")
    valid = read_rows(args.data, meta, "valid")
    groups = english_indices(identity, len(train), len(valid))
    sets = {}
    for name, indices in groups.items():
        source = valid if name == "test" else train
        sets["english_" + name] = collect(base, reader, source[indices], True)
        print(name, len(indices), flush=True)
    for name, questions in synthetic_sets().items():
        sets[name] = collect(base, reader, list(encode_cases(tok, questions)))
        print(name, len(questions), flush=True)
    save_atomic(
        args.output / "examples.pt",
        dict(
            binding=binding,
            base_seed=identity["seed"],
            reader_sha256=digest(args.reader),
            cutoff=reader.cutoff,
            sets={k: dict(v._asdict()) for k, v in sets.items()},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "reader", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    build(parser.parse_args())
