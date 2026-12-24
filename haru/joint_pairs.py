"""Check whether an edit helps the model follow a changed fact."""

import torch
from tokenizers import Tokenizer

from haru.eval_reasoning import SEED
from haru.joint_eval import load_trial, parser
from haru.joint_transfer import batch_scores
from haru.runtime import atomic_json
from haru.v4_relations import encode_pair, metrics, pairs


def score_pairs(models, rows):
    if not rows or len(rows) % 4:
        raise ValueError("Every pair needs two prompts with two options each")
    scores = {}
    for i in range(0, len(rows), 32):
        part = rows[i : i + 32]
        totals, _ = batch_scores(models, part)
        lengths = torch.tensor([len(ids) - start for ids, start in part])
        for key, (sums, _) in totals.items():
            scores.setdefault(key, []).append((sums / lengths).reshape(-1, 2, 2))
    return {k: torch.cat(parts) for k, parts in scores.items()}


def summarize(scores, reference):
    # Compare the preference for answer A before and after the fact changes.
    margin = scores[:, :, 0] - scores[:, :, 1]
    shift = margin[:, 0] - margin[:, 1]
    return dict(**metrics(scores, reference), right_direction=int((shift > 0).sum()), mean_shift=float(shift.mean()))


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    models, _, report = load_trial(args)
    if "pilot" not in models:
        raise ValueError("Use the continued models")
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    labels, rows = [], []
    for label, prompts, choices in pairs(16, SEED):
        labels.append(label)
        rows.extend(encode_pair(tok, prompts, choices))
    scores = score_pairs(models, rows)
    report.update(pair_seed=SEED, results={})
    for task in ("all", *sorted(set(labels))):
        mask = torch.tensor([task == "all" or label == task for label in labels])
        report["results"][task] = {k: summarize(v[mask], scores["dense"][mask]) for k, v in scores.items()}
    atomic_json(args.output, report)
    print(args.run, {k: v["strict"] for k, v in report["results"]["all"].items()}, flush=True)


if __name__ == "__main__":
    run(parser().parse_args())
