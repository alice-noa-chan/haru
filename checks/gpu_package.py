"""Build a minimal archive for the screened Korean GPU pilot only."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

CODE = (
    "haru/__init__.py",
    "haru/architecture/__init__.py",
    "haru/architecture/decoder.py",
    "haru/architecture/attention.py",
    "haru/architecture/reasoning.py",
    "haru/architecture/hunsu.py",
    "haru/profiles.py",
    "haru/runtime.py",
    "haru/v4_model.py",
    "haru/v4_pilot.py",
    "haru/pilot_state.py",
    "haru/pilot_restart.py",
    "haru/story_batches.py",
    "configs/architecture/100m.toml",
    "configs/haru/100m.toml",
)
FILES = ("train.bin", "valid.bin", "tokenizer.json")
EXPECTED = {
    "train.bin": "57e0e074c766da41e4530fba3f3239ca4e22e371e7185e5aba71c609e719f734",
    "valid.bin": "98f88dcfad7cd9436ae13bbf31360d0858f1f92979930e8b6dcc40d0d35e378a",
    "tokenizer.json": "2b2decf4f18f6338ad7cbe6206857de52666c852d8f0727a7a2a8ff6556c4d72",
}


def validate(meta):
    if (
        meta.get("pilot") is not True
        or meta.get("profile") not in ("haru_large", "haru-100m")
        or meta["sha256"] != EXPECTED
        or meta["train"]["windows"] != 8192
        or meta["valid"]["windows"] != 512
    ):
        raise ValueError("Only the screened pilot sample is allowed")


def bundle(output):
    sample = Path("runs/haru-gpu-pilot")
    validate(json.loads((sample / "manifest.json").read_bytes()))
    for name in FILES:
        if hashlib.sha256((sample / name).read_bytes()).hexdigest() != EXPECTED[name]:
            raise ValueError("Pilot data changed")
    members = [(Path(name), name) for name in CODE]
    members.extend((sample / name, "sample/" + name) for name in (*FILES, "manifest.json"))
    with tarfile.open(output, "x:gz") as archive:
        for path, name in members:
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(Path.cwd()):
                raise ValueError("Use regular project files only")
            info = tarfile.TarInfo(name)
            info.size = path.stat().st_size
            with path.open("rb") as reader:
                archive.addfile(info, reader)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    bundle(p.parse_args().output)
