"""Compare unmodified dense inference after auxiliary training on public validation questions."""

from pathlib import Path

from tokenizers import Tokenizer

from haru.aux_eval import load_models
from haru.aux_train import parser
from haru.gate_transfer import TASKS, evaluate_batches, questions
from haru.joint_transfer import batch_scores
from haru.reasoning_io import digest
from haru.runtime import atomic_json


def run(args):
    path = args.output / ("additional.json" if args.additional else "public.json")
    if path.exists():
        raise FileExistsError(path)
    models, _, report = load_models(args)
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    report["tasks"] = {}
    for key in TASKS:
        source = args.exclude / f"{key}-validation.parquet"
        sample = list(questions(key, source, 128 if args.additional else 160, confirm=args.additional))
        result = evaluate_batches(tok, sample, lambda rows: batch_scores(models, rows), references={"revisit": "early"})
        name = "hellaswag" if key == "data" else key
        for row in result["results"].values():
            # There is no extra reviewer during inference.
            row.pop("accepted")
        report["tasks"][name] = dict(**result, sha256=digest(source))
        print(report["settings"]["seed"], name, {k: v["correct"] for k, v in result["results"].items()}, flush=True)
    atomic_json(path, report)


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--exclude", type=Path, required=True)
    p.add_argument("--additional", action="store_true")
    run(p.parse_args())
