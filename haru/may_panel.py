"""Freeze an independent web evaluation panel without fitting or scoring a model."""

import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from haru.long_panels import datasets, parser, remove_matches
from haru.mix_trial import checksum
from haru.profiles import SORA_PILOT
from haru.reasoning_io import digest
from haru.recent_data import LENGTH, SNAPSHOT, host_split
from haru.runtime import atomic_json

MAY = "920eb8c4e32fa12109f2507a25a99652d87f8c7c4e8c019f2b6689a582d0b97c"


def validate(rows, excluded):
    seen = set()
    for row in rows:
        host, _ = host_split(row["url"])
        if host in seen or host in excluded:
            raise ValueError("Repeated web host in evaluation")
        if (
            row["split"] != "eval_only"
            or row["lang"] != "en"
            or not row["crawl_date"].startswith("2026-05-")
            or not 0.9 <= row["quality_score"] <= 1
            or not 0.9 <= row["language_score"] <= 1
        ):
            raise ValueError("Unexpected evaluation sample")
        seen.add(host)


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def candidates(source, tokenizer, start_document=0):
    if start_document < 0:
        raise ValueError("Use a nonnegative document offset")
    if digest(source) != MAY or digest(tokenizer) != SORA_PILOT["tokenizer.json"]:
        raise ValueError("Use the pinned May sample and original tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    ids, windows = [], []
    for i, row in enumerate(records(source)):
        if i < start_document:
            continue
        tokens = tok.encode(row["text"].strip()).ids
        if len(tokens) < LENGTH or tok.token_to_id("<pad>") in tokens or tok.token_to_id("<eos>") in tokens:
            continue
        tokens.append(tok.token_to_id("<eos>"))
        ids.append(i)
        windows.append(tokens[: LENGTH + 1])
        if len(windows) == 192:
            break
    if len(windows) != 192:
        raise ValueError("Need 192 complete evaluation candidates")
    return np.array(ids), np.asarray(windows, dtype="<u2")


def make(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if digest(args.june_docs) != SNAPSHOT:
        raise ValueError("Use the June source to verify host separation")
    june = {host_split(row["url"])[0] for row in records(args.june_docs)}
    ids, windows = candidates(args.may, args.data / "tokenizer.json", args.start_document)
    validate(records(args.may), june)
    _, tables, sources = datasets(args)
    kept = remove_matches(tables, {"may": windows})["may"]
    if len(kept) < 128:
        raise ValueError("Need 128 unrelated May windows")
    chosen = kept[:128]
    result = dict(
        source=MAY,
        sources=sources,
        june_hosts=len(june),
        candidates=len(windows),
        removed=len(windows) - len(kept),
        ids=ids[chosen].tolist(),
        windows=checksum(windows[chosen]),
    )
    if args.start_document:
        result["start_document"] = args.start_document
    atomic_json(args.output, result)
    print("May windows", len(chosen), "removed", result["removed"], flush=True)


def load_panel(path, source, tokenizer, sources):
    plan = json.loads(path.read_bytes())
    if plan["source"] != MAY or plan["sources"] != sources:
        raise ValueError("The source hashes changed")
    ids, windows = candidates(source, tokenizer, plan.get("start_document", 0))
    selected = windows[np.isin(ids, plan["ids"])]
    if len(selected) != 128 or checksum(selected) != plan["windows"]:
        raise ValueError("Unexpected May panel")
    return selected


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--start-document", type=int, default=0)
    p.add_argument("--may", type=Path, required=True)
    p.add_argument("--june-docs", type=Path, required=True)
    make(p.parse_args())
