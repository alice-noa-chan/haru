"""Load a matched dense model, tokenizer and optional review weights."""

import hashlib
import json
from dataclasses import asdict

import torch

from haru.architecture.links import LinkDecoder
from haru.architecture.peer import Peer
from haru.architecture.peer_gate import PeerDecoder, PeerGate
from haru.architecture.reasoning import ReasoningDecoder
from haru.architecture.recurrence import ContextReview
from haru.profiles import SORA_PILOT, load_profile, verify_profile_data
from haru.v4_pilot import verify_sample


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_base(profile, path, tokenizer):
    state = torch.load(path, map_location="cpu", weights_only=True)
    identity = state["identity"]
    product = identity.get("product")
    if product is None and profile.key == "sora" and identity["hashes"] == SORA_PILOT:
        product = profile.identity()
    if (
        not profile.matches_identity(product)
        or state["config"] != asdict(profile.config)
        or identity["config"] != state["config"]
    ):
        raise ValueError("The dense checkpoint does not match the requested profile")
    tokenizer_hash = digest(tokenizer)
    if tokenizer_hash != state["tokenizer_sha256"] or tokenizer_hash != identity["hashes"]["tokenizer.json"]:
        raise ValueError("Tokenizer does not match the dense checkpoint")
    base = profile.build()
    if "continuation" in identity:
        from haru.story_continuation import restore_gate

        restore_gate(base, identity)
    base.load_state_dict(state["model"])
    base.requires_grad_(False)
    binding = dict(product=product, base_sha256=digest(path), tokenizer_sha256=tokenizer_hash)
    return base, identity, binding


def load_sample(profile, root, identity):
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    hashes = verify_sample(root, meta)
    verify_profile_data(profile, meta, hashes)
    if (
        hashes != identity["hashes"]
        or meta["vocab"] != profile.config.vocab
        or meta.get("pad_id", -100) != identity.get("pad_id", -100)
        or not 0 < meta["length"] <= profile.config.context
    ):
        raise ValueError("Use the same sample and padding as the dense pilot")
    return meta


def load_head(path, binding):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["binding"] != binding:
        raise ValueError("Use the original Sora base and tokenizer")
    head = ContextReview(saved["source"])
    head.load_state_dict(saved["head"])
    return head.eval()


def load_peer(base, binding, root, mode, *, channels=192):
    if mode not in ("once", "repeat"):
        raise ValueError("Unknown peer mode")
    path = root / f"{mode}.pt"
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["binding"] != binding or state["mode"] != mode:
        raise ValueError("Peer mode or base checkpoint mismatch")
    peer = Peer(base, channels=channels)
    peer.load_state_dict(state["peer"])
    return peer.eval().requires_grad_(False)


def load_peer_decoder(base, binding, root, *, channels=192):
    decision = torch.load(root / "decision.pt", map_location="cpu", weights_only=True)
    if decision["binding"] != binding or decision["peer_sha256"] != digest(root / "repeat.pt"):
        raise ValueError("Decision needs the original peer, base and tokenizer")
    peer = load_peer(base, binding, root, "repeat", channels=channels)
    gate = PeerGate()
    gate.load_state_dict(decision["gate"])
    return PeerDecoder(base, peer, gate).eval()


def load_reader(base, binding, path):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["binding"] != binding:
        raise ValueError("Use the exact pilot and tokenizer for this reader")
    model = LinkDecoder(base, kind=state.get("kind", "offset"))
    model.reader.load_state_dict(state["reader"])
    return model.eval()


def load_review(base, binding, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["binding"] != binding:
        raise ValueError("These review weights belong to a different dense checkpoint")
    profile = load_profile(binding["product"]["profile"])
    model = ReasoningDecoder(base, parameter_limit=profile.parameter_limit)
    model.hunsu.load_state_dict(state["review"])
    if model.phase.shape != state["phase"].shape:
        raise ValueError("Unexpected number of reasoning phases")
    with torch.no_grad():
        model.phase.copy_(state["phase"])
    return model
