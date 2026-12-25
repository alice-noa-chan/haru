"""Continue a completed dense story model for two independently shuffled passes."""

import hashlib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from haru.architecture.gate_update import GateUpdate


def continuation_order(count, batch, seed):
    """Drop the incomplete batch separately each time and never mix two passes."""
    used = count // batch * batch
    if not used:
        raise ValueError("Each pass needs a full batch")
    return np.concatenate([np.random.default_rng(seed + i).permutation(count)[:used] for i in range(2)])


class StoryContinuation:
    def __init__(self, path, expected_hash):
        self.path = Path(path)
        self.expected_hash = expected_hash

    def prepare(self, model, product, hashes, steps, batch):
        with self.path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != self.expected_hash:
                raise ValueError("The starting checkpoint changed")
            stream.seek(0)
            saved = torch.load(stream, map_location="cpu", weights_only=True)
        origin = saved["identity"]
        if (
            saved["config"] != asdict(model.cfg)
            or origin["config"] != saved["config"]
            or saved["completed"] != steps
            or origin["updates"] != steps
            or origin["batch"] != batch
            or origin["hashes"] != hashes
            or saved["tokenizer_sha256"] != hashes.get("tokenizer.json")
            or (product is not None and not product.matches_identity(origin.get("product")))
            or "continuation" in origin
        ):
            raise ValueError("Use the final checkpoint of the original single pass on this pack")
        model.load_state_dict(saved["model"])
        model.blocks[-1].gate_update = GateUpdate(model.cfg, "channel")
        if product and sum(p.numel() for p in model.parameters()) >= product.parameter_limit:
            raise ValueError("The gate exceeds the parameter limit")
        return dict(parent_sha256=self.expected_hash, previous_updates=steps, extra_passes=2, gate="channel")


def restore_gate(model, identity):
    extra = identity.get("continuation")
    if extra is not None:
        if extra["gate"] != "channel" or extra["extra_passes"] != 2:
            raise ValueError("Unsupported continuation format")
        model.blocks[-1].gate_update = GateUpdate(model.cfg, "channel")
    return model
