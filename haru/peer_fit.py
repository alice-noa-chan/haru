"""Fit independent one-pass and recurrent peers to exactly the same text."""

import argparse
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from haru.architecture.peer import Peer, shared_prefix
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic


def train_pair(base, windows, *, channels=192):
    if len(windows) == 0 or len(windows) % 16:
        raise ValueError("Use complete four-update cycles")
    base.eval().requires_grad_(False)
    peers = {name: Peer(base, channels=channels) for name in ("once", "repeat")}
    optimizers = {
        name: torch.optim.AdamW(peer.parameters(), lr=0.001, betas=(0.9, 0.95)) for name, peer in peers.items()
    }
    history = {name: {} for name in peers}
    for step, batch in enumerate(windows.split(4), 1):
        anchor, rope = shared_prefix(base, batch[:, :-1])
        for name, peer in peers.items():
            depth = 1 if name == "once" else (1, 2, 4, 8)[(step - 1) % 4]
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            scores = peer.predict(base, anchor, rope, depth)
            loss = F.cross_entropy(scores.flatten(0, 1), batch[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(peer.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step <= 4 or (step - 1) % 64 >= 60:
                history[name][step] = loss.item()
        if step % 64 == 0:
            print("Peer update", step, flush=True)
    return peers, history


def training_windows(base_path, data, offset, count):
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, base_path, data / "tokenizer.json")
    meta = load_sample(profile, data, identity)
    rows = read_rows(data, meta, "train")
    indices = unused_rows(identity, len(rows), offset + count)[offset:]
    batch = torch.tensor(rows[indices, :129], dtype=torch.long)
    if batch.shape != (count, 129):
        raise ValueError("Expected 128 prediction targets per window")
    order = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
    return base.eval(), binding, batch, order


def run(args):
    base, binding, windows, order = training_windows(args.base, args.data, 0, 1024)
    args.output.mkdir(parents=True, exist_ok=False)
    peers, history = train_pair(base, windows)
    files = {}
    for name, peer in peers.items():
        path = args.output / f"{name}.pt"
        save_atomic(path, dict(binding=binding, mode=name, peer=peer.state_dict()))
        files[name] = digest(path)
    params = sum(p.numel() for p in peers["repeat"].parameters())
    atomic_json(
        args.output / "fit.json",
        dict(
            binding=binding,
            order=order,
            targets=1024 * 128,
            peer_parameters=params,
            parameters=params + sum(p.numel() for p in base.parameters()),
            heads=files,
            history=history,
        ),
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    return p


if __name__ == "__main__":
    run(parser().parse_args())
