"""Score exported dense checkpoints on the two development sets and paired facts."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json


@torch.inference_mode()
def likelihood(model, rows):
    device = model.embedding.weight.device
    tokens = torch.nn.utils.rnn.pad_sequence([torch.tensor(r[0]) for r in rows], batch_first=True).to(device)
    lengths = [len(ids) - start for ids, start, *_ in rows]
    if any(start < 1 or len(ids) > 513 or start >= len(ids) or norm <= 0 for ids, start, _, _, norm in rows):
        raise ValueError("Invalid answer boundary or scale")
    row = torch.tensor([i for i, n in enumerate(lengths) for _ in range(n)], device=device)
    pos = torch.tensor([t for ids, start, *_ in rows for t in range(start - 1, len(ids) - 1)], device=device)
    logits = model(tokens[:, :-1], positions=(row, pos))
    ll = -F.cross_entropy(logits.float(), tokens[row, pos + 1], reduction="none")
    # Sum on CPU in answer order. Results do not depend on GPU scatter order.
    sums = torch.zeros(len(rows)).scatter_add_(0, row.cpu(), ll.cpu())
    return sums / torch.tensor([item[-1] for item in rows])


def evaluate(model, task, strict=False):
    gold = task["gold"]
    choices = [{} for _ in gold]
    rows = task["rows"]
    for start in range(0, len(rows), 32):
        part = rows[start : start + 32]
        values = likelihood(model, part)
        if not torch.isfinite(values).all():
            raise ValueError("Invalid likelihood")
        for (_, _, i, j, _), score in zip(part, values.tolist(), strict=True):
            if j in choices[i]:
                raise ValueError("Duplicate option")
            choices[i][j] = score
    if any(len(opts) < 2 or answer not in opts for answer, opts in zip(gold, choices, strict=True)):
        raise ValueError("Missing answer option")
    predictions = [max(sorted(opts), key=opts.get) for opts in choices]
    if strict:
        predictions = [pred if opts[0] != opts[1] else -1 for pred, opts in zip(predictions, choices, strict=True)]
    correct = [a == b for a, b in zip(gold, predictions, strict=True)]
    result = dict(items=len(gold), correct=sum(correct), predictions=predictions)
    if strict:
        result["strict"] = sum(a and b for a, b in zip(correct[::2], correct[1::2], strict=True))
    return result


def load_export(path, tok):
    record = json.loads(path.with_suffix(".json").read_bytes())
    if record["sha256"] != digest(path):
        raise ValueError("Wrong checkpoint file")
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = record["settings"]
    if state["settings"] != cfg or state["arm"] != record["arm"] or state["arm"] != path.stem:
        raise ValueError("Checkpoint and training result disagree")
    token_hash = cfg["binding"]["tokenizer_sha256"] if "binding" in cfg else cfg["hashes"]["tokenizer.json"]
    if tok != token_hash:
        raise ValueError("The question tokenizer does not match")
    model = load_profile("sora").build()
    model.load_state_dict(state["model"])
    return model


def original_pilot(path, tokenizer, expected):
    if digest(tokenizer) != expected:
        raise ValueError("The question tokenizer does not match the original pilot")
    model, _, _ = load_base(load_profile("sora"), path, tokenizer)
    return model


def run(args):
    data = json.loads(args.questions.read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    for path in args.models:
        out = args.output / (path.parent.name + "-" + path.stem + ".json")
        if out.exists():
            raise FileExistsError(out)
        if args.pilot_tokenizer:
            model = original_pilot(path, args.pilot_tokenizer, data["tokenizer"])
        else:
            model = load_export(path, data["tokenizer"])
        model = model.to(args.device).eval()
        results = {k: evaluate(model, t, k == "pairs") for k, t in data["tasks"].items()}
        atomic_json(out, dict(model=digest(path), questions=digest(args.questions), results=results))
        print(
            path,
            [sum(v["correct"] for k, v in results.items() if k.startswith(p + "/")) for p in ("first", "second")],
            results["pairs"]["strict"],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", type=Path, nargs="+")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--questions", type=Path, required=True)
    p.add_argument("--pilot-tokenizer", type=Path, help="Load original dense pilot files with this tokenizer")
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
