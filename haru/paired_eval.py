"""Estimate stopping gains on training text, then score fixed and adaptive peer passes."""

import json

import numpy as np
import torch

from haru.architecture.peer import Peer, project, shared_prefix
from haru.architecture.peer_gate import statistics
from haru.architecture.stopping import JointPeerDecoder, decide
from haru.architecture.teaching import losses
from haru.joint_eval import paired, validation_order
from haru.mix_trial import checksum
from haru.paired_train import inputs, parser
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, save_atomic


def predictions(model, rows):
    base = model.base
    anchor, rope = shared_prefix(base, rows[:, :-1])
    draft = project(base, base.norm, base.blocks[-1](anchor, rope))
    for depth, state in model.peer.passes(anchor, rope, 8):
        peer = project(base, model.peer.norm, state)
        yield depth, draft, peer, statistics(draft, peer, depth)


@torch.no_grad()
def fit_rules(model, windows):
    features = {}
    gains = {}
    for rows in windows.split(1):
        target = rows[:, 1:]
        for depth, draft, peer, stats in predictions(model, rows):
            if depth == 1:
                baseline = losses(draft, target)
            features.setdefault(depth, []).append(stats.flatten(0, 1))
            gains.setdefault(depth, []).append(baseline - losses(torch.lerp(draft, peer, 0.25), target))
    for depth, data in features.items():
        current = torch.cat(gains[depth])
        later = torch.cat(gains[2 * depth]) if depth < 8 else current
        model.rules[str(depth)].fit(torch.cat(data), torch.stack((current, later), 1))


@torch.inference_mode()
def evaluate(model, control, windows):
    loss, top = {}, {}
    counts = {n: 0 for n in (1, 2, 4, 8)}
    accepted = 0
    for rows in windows.split(1):
        target = rows[:, 1:]

        def record(name, scores):
            loss.setdefault(name, []).append(losses(scores, target).view_as(target).double().numpy())
            top.setdefault(name, []).append(scores.argmax(-1).numpy())

        record("dense", control(rows[:, :-1]))
        active = torch.ones_like(target, dtype=torch.bool)
        for depth, draft, peer, stats in predictions(model, rows):
            if depth == 1:
                record("off", draft)
                final = draft
            blend = torch.lerp(draft, peer, 0.25)
            record(f"peer_{depth}", peer)
            record(f"mix_{depth}", blend)
            accept, more = decide(model.rules[str(depth)](stats), depth, 8)
            stop = active & ~more
            counts[depth] += int(stop.sum())
            accepted += int((stop & accept).sum())
            final = torch.where((stop & accept).unsqueeze(-1), blend, final)
            active &= more
        record("adaptive", final)
    loss = {k: np.concatenate(v) for k, v in loss.items()}
    top = {k: np.concatenate(v) for k, v in top.items()}
    if not all(np.isfinite(v).all() for v in loss.values()):
        raise ValueError("Non-finite evaluation")

    def against(ref):
        return {k: paired(loss, top, windows[:, 1:].numpy(), k, ref) for k in loss}

    return dict(
        against_dense=against("dense"),
        against_draft=against("off"),
        stops=counts,
        accepted=accepted,
        mean_passes=sum(k * v for k, v in counts.items()) / sum(counts.values()),
    )


def load_joint(folder, profile, training):
    if digest(folder / "model.pt") != training["sha256"]:
        raise ValueError("Joint model changed")
    state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    if state["info"] != training["info"]:
        raise ValueError("Unexpected model settings")
    base = profile.build()
    base.load_state_dict(state["base"])
    peer = Peer(base)
    peer.load_state_dict(state["peer"])
    del state
    return JointPeerDecoder(base, peer).eval()


def load_pair(args, profile, reference):
    folder = args.output / args.arm
    training = json.loads((folder / "train.json").read_bytes())
    info = training["info"]
    settings = reference["settings"]
    if (
        info["control"] != digest(args.control / "train.json")
        or info["arm"] != args.arm
        or info["order"] != settings["order"]
    ):
        raise ValueError("Unmatched peer training record")
    model = load_joint(folder, profile, training)
    saved = torch.load(args.control / "dense.pt", map_location="cpu", weights_only=True)
    if saved["settings"] != settings or saved["arm"] != "dense":
        raise ValueError("Wrong dense baseline")
    control = profile.build()
    control.load_state_dict(saved["model"])
    return model, control.eval(), training


def run(args):
    folder = args.output / args.arm
    if (folder / "evaluation.json").exists() or (folder / "rules.pt").exists():
        raise FileExistsError("Use a fresh evaluation folder")
    profile, meta, order, reference = inputs(args)
    model, control, training = load_pair(args, profile, reference)
    train = read_rows(args.data, meta, "train")
    # Replay the same shuffle and skip the pilot and every row used in the arm.
    shuffled = np.random.default_rng(reference["settings"]["seed"]).permutation(len(train))
    offset = np.flatnonzero(shuffled == order[-1, -1]).item() + 1
    calibration = shuffled[offset : offset + 16]
    if len(calibration) != 16 or np.intersect1d(order, calibration).size:
        raise ValueError("Missing disjoint calibration rows")
    fit_rules(model, torch.tensor(train[calibration], dtype=torch.long))
    print("Fitted stopping rules", flush=True)
    valid = read_rows(args.data, meta, "valid")
    indices = validation_order(len(valid))[:64]
    result = evaluate(model, control, torch.tensor(valid[indices], dtype=torch.long))
    save_atomic(folder / "rules.pt", dict(model=training["sha256"], rules=model.rules.state_dict()))
    report = dict(
        training=training,
        product=profile.identity(),
        tokenizer=reference["settings"]["binding"]["tokenizer_sha256"],
        rules=digest(folder / "rules.pt"),
        parameters=sum(p.numel() for p in model.parameters()),
        calibration=checksum(calibration),
        validation=checksum(indices),
        targets=len(indices) * 256,
        **result,
    )
    atomic_json(folder / "evaluation.json", report)
    print(args.arm, {k: round(v["delta_nll"], 5) for k, v in result["against_dense"].items()}, flush=True)
    print(result["stops"], result["accepted"])


if __name__ == "__main__":
    run(parser().parse_args())
