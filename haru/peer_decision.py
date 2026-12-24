"""Learn expected gains from a held-out part of the pilot training split."""

import torch
from torch.nn import functional as F

from haru.architecture.peer import Peer, project, shared_prefix
from haru.architecture.peer_gate import PeerDecoder, PeerGate, statistics
from haru.peer_fit import parser, training_windows
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import save_atomic


def gains(draft, advice, gold):
    def nll(logits):
        return F.cross_entropy(logits.flatten(0, 1), gold.reshape(-1), reduction="none")

    original = nll(draft)
    return torch.stack([original - nll(torch.lerp(draft, advice, a)) for a in (0.25, -0.25)], 1)


@torch.no_grad()
def examples(base, peer, windows):
    inputs, targets = [], []
    for i, rows in enumerate(windows.split(2)):
        n = (1, 2, 4, 8)[i % 4]
        anchor, rope = shared_prefix(base, rows[:, :-1])
        draft = project(base, base.norm, base.blocks[-1](anchor, rope))
        advice = peer.predict(base, anchor, rope, n)
        inputs.append(statistics(draft, advice, n).flatten(0, 1))
        targets.append(gains(draft, advice, rows[:, 1:]))
    return torch.cat(inputs), torch.cat(targets)


def fit(inputs, targets):
    torch.manual_seed(783)
    gate = PeerGate()
    gate.mean.copy_(inputs.mean(0))
    gate.scale.copy_(inputs.std(0).clamp_min(1e-4))
    optimizer = torch.optim.AdamW(gate.parameters(), lr=0.003)
    for _ in range(6):
        for idx in torch.randperm(len(inputs)).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(gate(inputs[idx]), targets[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
    return gate.eval()


def read_peer(base, binding, root, mode, *, channels=192):
    path = root / f"{mode}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["binding"] != binding or state["mode"] != mode:
        raise ValueError("Peer mode or base checkpoint mismatch")
    peer = Peer(base, channels=channels)
    peer.load_state_dict(state["peer"])
    return peer.eval().requires_grad_(False)


def run(args):
    path = args.output / "decision.pt"
    if path.exists() or (args.output / "decision.json").exists():
        raise FileExistsError(path)
    base, binding, windows, order = training_windows(args.base, args.data, 1024, 256)
    peer = read_peer(base, binding, args.output, "repeat")
    inputs, targets = examples(base, peer, windows)
    gate = fit(inputs, targets)
    model = PeerDecoder(base, peer, gate)
    fingerprint = digest(args.output / "repeat.pt")
    save_atomic(path, dict(binding=binding, peer_sha256=fingerprint, gate=gate.state_dict()))
    report = dict(
        binding=binding,
        order=order,
        targets=len(inputs),
        gate_sha256=digest(path),
        peer_sha256=fingerprint,
        parameters=sum(p.numel() for p in model.parameters()),
        mean_gains=targets.mean(0).tolist(),
    )
    atomic_json(args.output / "decision.json", report)
    print(report["parameters"], report["mean_gains"], flush=True)


if __name__ == "__main__":
    run(parser().parse_args())
