"""Count next-token corrections with and without the trained review path."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from haru.runtime import atomic_json
from haru.v4_model import Config, Decoder
from haru.v4_pilot import backend_for, read_rows, verify_sample


def count_edits(full, draft, gate, targets):
    hit = full.argmax(-1) == targets
    before = draft.argmax(-1) == targets
    return torch.stack(
        [
            hit.sum(),
            before.sum(),
            (hit & ~before).sum(),
            (~hit & before).sum(),
            gate.float().sigmoid().sum(),
            torch.ones_like(hit).sum(),
        ]
    )


@torch.inference_mode()
def audit(root, folder, limit, device):
    state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    model = Decoder(Config(**state["config"]))
    model.load_state_dict(state["model"])
    model.eval().to(device)
    meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    hashes = verify_sample(root, meta)
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if report["source"] != meta or report.get("sample_sha256", hashes) != hashes:
        raise ValueError("Use the original training sample")
    valid = read_rows(root, meta, "valid")[:limit]
    if not len(valid) or limit < 1:
        raise ValueError("Set a positive validation row limit")
    stats = torch.zeros(6, dtype=torch.float64, device=device)
    kernel = backend_for(device, "auto")
    backend = {
        "efficient": SDPBackend.EFFICIENT_ATTENTION,
        "flash": SDPBackend.FLASH_ATTENTION,
        "math": SDPBackend.MATH,
    }[kernel]
    dtype = torch.bfloat16 if kernel == "flash" else torch.float16
    with sdpa_kernel(backend), torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
        for i in range(0, len(valid), 16):
            batch = torch.as_tensor(np.array(valid[i : i + 16], dtype=np.int64), device=device)
            full, draft, gate = model(batch[:, :-1], compare=True)
            stats += count_edits(full, draft, gate, batch[:, 1:])
    a, b, fix, breaks, gate, n = stats.tolist()
    return dict(
        tokens=int(n), correct=int(a), draft_correct=int(b), fixes=int(fix), regressions=int(breaks), mean_gate=gate / n
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--limit", type=int, default=1145)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    result = audit(args.data, args.run, args.limit, torch.device(args.device))
    atomic_json(args.run / f"audit-{args.device}.json", result)
    print(result)
