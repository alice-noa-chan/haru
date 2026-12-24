"""Load model identities separately from shared Haru architecture dimensions."""

import argparse
import tomllib
from dataclasses import dataclass
from pathlib import Path

import torch

from haru.architecture import Config, Decoder

ROOT = Path(__file__).resolve().parents[1] / "configs"
PROFILES = {"haru": "haru/v4.toml", "sora": "sora/v1.toml", "scale-100m": "scaling/100m.toml"}
PILOTS = ("haru", "sora")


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

    def build(self):
        return Decoder(self.config, parameter_limit=self.parameter_limit)


def load_profile(key):
    if key not in PROFILES:
        raise ValueError(f"Unknown model profile: {key}")
    with (ROOT / PROFILES[key]).open("rb") as f:
        model = tomllib.load(f)
    size = model.pop("size")
    if model["architecture"] != "haru" or size not in ("20m", "100m"):
        raise ValueError("Unknown architecture or scale")
    with (ROOT / "architecture" / f"{size}.toml").open("rb") as f:
        shape = tomllib.load(f)
    return Profile(key=key, **model, config=Config(**shape["decoder"]), parameter_limit=shape["parameter_limit"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    profile = load_profile(parser.parse_args().profile)
    with torch.device("meta"):
        count = sum(p.numel() for p in profile.build().parameters())
    print(profile.name, profile.domain, f"{count:,} parameters")


if __name__ == "__main__":
    main()
