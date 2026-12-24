"""Load a matched dense model, tokenizer and optional review weights."""

import hashlib
import json
from dataclasses import asdict

import torch

from haru.architecture.links import LinkDecoder
from haru.architecture.reasoning import ReasoningDecoder
from haru.architecture.recurrence import ContextReview
from haru.profiles import SORA_PILOT, verify_profile_data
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
        product != profile.identity()
        or state["config"] != asdict(profile.config)
        or identity["config"] != state["config"]
    ):
        raise ValueError("The dense checkpoint does not match the requested profile")
    tokenizer_hash = digest(tokenizer)
    if tokenizer_hash != state["tokenizer_sha256"] or tokenizer_hash != identity["hashes"]["tokenizer.json"]:
        raise ValueError("Tokenizer does not match the dense checkpoint")
    base = profile.build()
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
    model = ReasoningDecoder(base)
    model.hunsu.load_state_dict(state["review"])
    if model.phase.shape != state["phase"].shape:
        raise ValueError("Unexpected number of reasoning phases")
    with torch.no_grad():
        model.phase.copy_(state["phase"])
    return model
