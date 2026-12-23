"""Run one bounded Colab pilot and keep the last verified checkpoint locally."""

import argparse
import hashlib
import json
import secrets
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from haru.v4_pilot import verify_sample
from haru.v4_trial import settings


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def install(source, destination, expected):
    if sha256(source) != expected:
        raise ValueError("Download failed verification. The previous checkpoint is still available.")
    source.replace(destination)


def stops(completed, until, interval):
    if not 0 <= completed < until <= 6104 or interval <= 0 or interval % 320:
        raise ValueError("Use a later step up to 6104 and a positive multiple of 320 for the backup interval")
    return [*range((completed // interval + 1) * interval, until, interval), until]


def run(session, data, output, arm, seed, until, interval):
    import torch

    args, _ = settings(data, output, arm, seed, until, False)
    folder = args.output
    if (folder / "model.pt").exists():
        raise FileExistsError("The local pilot is already complete")
    folder.mkdir(parents=True, exist_ok=True)
    hashes = verify_sample(data, json.loads((data / "manifest.json").read_text(encoding="utf-8")))
    resume = folder / "resume.pt"
    completed = 0
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        if state["identity"]["hashes"] != hashes or state["identity"]["seed"] != seed:
            raise ValueError("The local checkpoint uses a different sample or seed")
        completed = state["completed"]
        del state
    targets = stops(completed, until, interval)
    remote = "/content/pilot-" + secrets.token_hex(8)
    trial = f"{remote}/{arm}-{seed}"

    def colab(action, *options, code=None):
        subprocess.run(["colab", action, "-s", session, *map(str, options)], input=code, text=True, check=True)

    # Each invocation gets a new directory. Never overwrite another job on the VM.
    if completed:
        colab("exec", code=f"from pathlib import Path\nPath({trial!r}).mkdir(parents=True)")
        colab("upload", resume, trial + "/resume.pt")
    for step in targets:
        final = step == args.updates
        files = ["model.pt", "report.json"] if final else ["resume.pt", "progress.json"]
        receipt = f"checks-{step}.json"
        command = [
            "-m",
            "haru.v4_trial",
            "--data",
            "/content/clean",
            "--output",
            remote,
            "--arm",
            arm,
            "--seed",
            str(seed),
            "--until",
            str(step),
        ]
        if completed:
            command.append("--resume")
        code = f"""
import hashlib, json, subprocess, sys
from pathlib import Path
from haru.v4_pilot import verify_sample
root = Path('/content/clean')
if verify_sample(root, json.loads((root/'manifest.json').read_text())) != {hashes!r}:
    raise ValueError('Colab has a different sample')
result = subprocess.run([sys.executable] + {command!r}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(result.stdout[-2000:])
result.check_returncode()
folder = Path({trial!r})
digests = {{}}
for name in {files!r}:
    with (folder/name).open('rb') as handle:
        digests[name] = hashlib.file_digest(handle, 'sha256').hexdigest()
(folder/{receipt!r}).write_text(json.dumps(digests))
"""
        colab("exec", "--timeout", "5400", code=code)
        with TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            for name in [receipt, *files]:
                colab("download", trial + "/" + name, stage / name)
            checks = json.loads((stage / receipt).read_text(encoding="utf-8"))
            report = json.loads((stage / files[1]).read_text(encoding="utf-8"))
            if (report if final else report[-1])["updates"] != step:
                raise ValueError("Downloaded a different training step")
            for name in reversed(files):
                install(stage / name, folder / name, checks[name])
        completed = step
        print(f"Saved {arm} at step {step}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session", required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--arm", required=True)
    p.add_argument("--seed", default=1337, type=int)
    p.add_argument("--until", type=int, default=320)
    p.add_argument("--interval", default=320, type=int)
    args = p.parse_args()
    run(**vars(args))


if __name__ == "__main__":
    main()
