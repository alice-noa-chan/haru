"""Count possible reader interventions on ordinary answer tokens without using gold labels."""

import argparse
import gzip
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from haru.answer_cache import request_hash
from haru.architecture.links import follow, make_reader
from haru.profiles import load_profile
from haru.reasoning_io import digest
from haru.runtime import atomic_json


@torch.inference_mode()
def screen(reader, pairs, context, *, affected=None):
    total = candidates = possible = 0
    # Match the harness order within each answer, including left truncation.
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    for offset in range(0, len(pairs), 64):
        inputs = []
        spans = []
        for index in order[offset : offset + 64]:
            prompt, answer = pairs[index]
            if not prompt or not 0 < len(answer) <= context:
                raise ValueError("Invalid answer boundaries")
            seq = (prompt + answer)[-context - 1 : -1]
            inputs.append(torch.tensor(seq))
            spans.append(range(len(seq) - len(answer), len(seq)))
        ids = pad_sequence(inputs, batch_first=True)
        links, start = reader(ids)
        row = torch.tensor([i for i, span in enumerate(spans) for _ in span])
        col = torch.tensor([j for span in spans for j in span])
        total += len(row)
        selected = (start[row, col].softmax(-1)[:, 0] < 0.5).nonzero().flatten()
        candidates += len(selected)
        for group in selected.split(64):
            if len(group) == 0:
                continue
            r, c = row[group], col[group]
            # Completed mass only increases. The last pass bounds every earlier effort.
            for _, done in follow(ids[r], c, links[r], start[r], reader.vocab, 8):
                pass
            accepted = done.amax(-1) > 0.5
            possible += int(accepted.sum())
            if affected is not None:
                affected.update(order[offset + i] for i in r[accepted].tolist())
    return dict(answer_tokens=total, requests=candidates, possible=possible)


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    with gzip.open(args.requests, "rt", encoding="utf8") as f:
        data = json.load(f)
    ref = json.loads(args.reference.read_bytes())["settings"]
    if data["tokenizer"] != ref["tokenizer"] or request_hash(data["pairs"]) != ref["requests"]:
        raise ValueError("Use the reference harness inputs")
    cfg = load_profile("sora").config
    results = {}
    for path in args.readers:
        state = torch.load(path, map_location="cpu", weights_only=True)
        binding = state["binding"]
        if binding["base_sha256"] != ref["model"] or binding["tokenizer_sha256"] != ref["tokenizer"]:
            raise ValueError("Reader and reference must use the same base and tokenizer")
        reader = make_reader(cfg.vocab, state.get("kind", "offset"))
        reader.load_state_dict(state["reader"])
        result = screen(reader.eval(), data["pairs"], min(512, cfg.context))
        results[digest(path)] = result
        print(path, result, flush=True)
    atomic_json(args.output, dict(reference=digest(args.reference), pairs=len(data["pairs"]), results=results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("requests", "reference", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("readers", type=Path, nargs="+")
    run(p.parse_args())
