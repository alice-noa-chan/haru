"""Load model identities separately from shared Haru architecture dimensions."""

import argparse
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from haru.architecture import Config, Decoder
from haru.architecture.reasoning import ReasoningDecoder

ROOT = Path(__file__).resolve().parents[1] / "configs"
PROFILES = {
    "haru": "haru/v4.toml",
    "sora": "sora/v1.toml",
    "haru_large": "haru/100m.toml",
    "haru-100m": "haru/100m.toml",
    "sora-100m": "sora/100m.toml",
    "scale-100m": "scaling/100m.toml",
}
# The historical review experiments only use the two original pilots.
PILOTS = ("haru", "sora")
LARGE_STORY_PROFILES = ("haru_large", "haru-100m")
STORY_PROFILES = ("haru", *LARGE_STORY_PROFILES)
ENGLISH_PROFILES = ("sora", "sora-100m")
DENSE_PROFILES = STORY_PROFILES + ENGLISH_PROFILES

# The filtered English pilot predates model names in the data manifest.
SORA_PILOT = {
    "train.bin": "b62f71519bfad393937b63c83dfd3be6a7f8ee785a31b9c012615f87540aac5e",
    "valid.bin": "fe4114c12f25e7d5d19afce768a938913f6484c2a7847d19a68160775d7d95c1",
    "tokenizer.json": "cf1e6cf8c93284b31efee9c601eb27970aeae42da21c284cf6b6f6923fc30239",
}


def canonical_key(key):
    return "haru_large" if key == "haru-100m" else key


def verify_profile_data(profile, meta, hashes):
    key = canonical_key(meta.get("profile"))
    if key is None and hashes == SORA_PILOT:
        key = "sora"
    if key != profile.key or meta.get("sha256") != hashes or set(hashes) != set(SORA_PILOT):
        raise ValueError("Use the verified training data and tokenizer for this model profile")
    if key not in DENSE_PROFILES:
        raise ValueError("The generic size estimate has no training data")
    if meta.get("vocab") != profile.config.vocab or not 1 <= meta.get("length", 0) <= profile.config.context:
        raise ValueError("Check the profile vocabulary and context length")
    if key in STORY_PROFILES and meta.get("pad_id") != 0:
        raise ValueError("Story data requires pad ID zero")
    if key in ENGLISH_PROFILES:
        padded = meta.get("keep_endings") is True
        if meta.get("pad_id", -100) != (0 if padded else -100) or (padded and not meta.get("balance_tails")):
            raise ValueError("Use pad ID zero only with Sora data prepared with --keep-endings")


@dataclass(frozen=True)
class Profile:
    key: str
    name: str
    architecture: str
    domain: str
    language: str
    config: Config
    parameter_limit: int

    def identity(self):
        return dict(
            profile=self.key, name=self.name, architecture=self.architecture, domain=self.domain, language=self.language
        )

    def matches_identity(self, product):
        current = self.identity()
        if product == current:
            return True
        return self.key == "haru_large" and product == dict(current, profile="haru-100m", name="Haru-100M-study")

    def build(self, *, reasoning=False, checkpoint_blocks=False):
        base = Decoder(self.config, parameter_limit=self.parameter_limit, checkpoint_blocks=checkpoint_blocks)
        if reasoning:
            return ReasoningDecoder(base, parameter_limit=self.parameter_limit)
        return base


def load_profile(key):
    key = canonical_key(key)
    if key not in PROFILES:
        raise ValueError(f"Unknown model profile: {key}")
    with (ROOT / PROFILES[key]).open("rb") as f:
        model = tomllib.load(f)
    size = model.pop("size")
    if model["architecture"] != "haru" or size not in ("20m", "100m"):
        raise ValueError("Unknown architecture or scale")
    with (ROOT / "architecture" / f"{size}.toml").open("rb") as f:
        shape = tomllib.load(f)
    if key == "haru" and (size != "20m" or shape["parameter_limit"] != 20_000_000):
        raise ValueError("Haru must stay below 20 million parameters")
    return Profile(key=key, **model, config=Config(**shape["decoder"]), parameter_limit=shape["parameter_limit"])


def checkpoint_decoder(identity):
    """Only a matching named profile can raise the historical 20M limit."""
    product = identity.get("product")
    if product is None:
        return Decoder(Config(**identity["config"]))
    key = product.get("profile")
    if key not in DENSE_PROFILES:
        raise ValueError("Unknown dense checkpoint profile")
    profile = load_profile(key)
    if not profile.matches_identity(product) or identity["config"] != asdict(profile.config):
        raise ValueError("Checkpoint dimensions or model name differ from the profile")
    model = profile.build()
    if "continuation" in identity:
        from haru.story_continuation import restore_gate

        restore_gate(model, identity)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--reasoning", action="store_true", help="Include the shared loop and reviewer")
    args = parser.parse_args()
    profile = load_profile(args.profile)
    with torch.device("meta"):
        count = sum(p.numel() for p in profile.build(reasoning=args.reasoning).parameters())
    print(profile.name, profile.domain, f"{count:,} parameters")


if __name__ == "__main__":
    main()
