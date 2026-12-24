"""Encode development questions locally, separately from all training inputs."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from haru.eval_reasoning import SEED
from haru.gate_transfer import TASKS, questions
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.transfer_probe import encode
from haru.v4_relations import encode_pair, pairs


def prepare(tokenizer, exclude):
    tok = Tokenizer.from_file(str(tokenizer))
    report = dict(tokenizer=digest(tokenizer), tasks={})
    for key in TASKS:
        path = exclude / (key + "-validation.parquet")
        name = "hellaswag" if key == "data" else key
        for group, count, confirm in (("first", 160, False), ("second", 128, True)):
            samples = list(questions(key, path, count, confirm=confirm))
            report["tasks"][group + "/" + name] = dict(
                rows=encode(tok, samples), gold=[v[2] for v in samples], sha256=digest(path)
            )
    rows = []
    for i, (_, prompts, choices) in enumerate(pairs(16, SEED)):
        for j, (ids, start) in enumerate(encode_pair(tok, prompts, choices)):
            rows.append((ids, start, 2 * i + j // 2, j % 2, len(ids) - start))
    report["tasks"]["pairs"] = dict(rows=rows, gold=[0, 1] * (len(rows) // 4), seed=SEED)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tokenizer", "exclude", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    atomic_json(args.output, prepare(args.tokenizer, args.exclude))
