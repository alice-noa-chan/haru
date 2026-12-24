"""Learn the value of accepting an edit and the value of one more stage."""

import json

import torch

from haru.architecture.candidates import correction
from haru.architecture.reasoning import EFFORTS
from haru.architecture.value import DEPTHS, ValueDecoder, ValueReview, advance, signals
from haru.context_measure import summarize
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.v4_pilot import save_atomic
from haru.value_data import inputs, load_examples, parser


def realized(change, target):
    """An edit cannot change the loss of a target outside the shortlist."""
    return change.gather(1, target.clamp_min(0)[:, None]).flatten().masked_fill(target < 0, 0)


def fit_scale(data):
    """Fit one positive multiplier to the conditional scores of the top 16."""
    inside = data.target >= 0
    if not inside.any():
        return 1.0
    scores = data.values[inside].double()
    correct = scores.gather(1, data.target[inside, None]).mean()
    lo, hi = 0.5, 2.0
    # The derivative of conditional cross entropy increases with the multiplier.
    for _ in range(24):
        mid = (lo + hi) / 2
        expected = ((scores * mid).softmax(1) * scores).sum(1).mean()
        if expected < correct:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


@torch.no_grad()
def fit(review, data):
    features, gain = {}, {}
    for chunk in torch.arange(len(data.target)).split(2048):
        batch = data.take(chunk)
        change = torch.zeros_like(batch.values)
        start = 0
        for depth in DEPTHS:
            change = advance(review.head, batch.values, batch.fields, change, start, depth)
            features.setdefault(depth, []).append(signals(batch.values, batch.fields, change))
            gain.setdefault(depth, []).append(realized(change, batch.target))
            start = depth
    for depth in DEPTHS:
        now = torch.cat(gain[depth])
        later = torch.cat(gain[depth * 2]) if depth < 8 else now
        review.rules[str(depth)].fit(torch.cat(features[depth]), torch.stack((now, later), 1))
    return fit_scale(data)


def policies(review, values, fields, scale, *, fixed_depths=True):
    zeros = torch.zeros(len(values), dtype=torch.long, device=values.device)
    yield "scale", correction(values, (scale - 1) * values), zeros
    delta, risk = review.head(fields)
    change = correction(values, delta)
    yield "always", change, zeros + 1
    yield "error", change.masked_fill(risk[:, None] <= 0, 0), zeros + 1
    if fixed_depths:
        for depth in DEPTHS[1:]:
            change = advance(review.head, values, fields, change, depth // 2, depth)
            yield f"fixed_{depth}", change, zeros + depth
    for effort, limit in EFFORTS.items():
        if limit:
            yield effort, *review(values, fields, limit)


@torch.inference_mode()
def evaluate(review, data, scale, width=128):
    expected = data.target.view(-1, width)
    baseline = data.old_loss.view_as(expected).double()
    original = torch.zeros_like(expected)
    seen = data.seen.view_as(expected)
    results = {}
    for name, change, used in policies(review, data.values, data.fields, scale):
        loss = baseline - realized(change, data.target).view_as(expected).double()
        choice = (data.values + change).argmax(1).view_as(expected)
        row = summarize(loss, choice, baseline, original, expected, seen)
        row["applied"] = int((change != 0).any(1).sum())
        row["passes"] = {str(n): int((used == n).sum()) for n in (0, *DEPTHS)}
        row["mean_passes"] = used.double().mean().item()
        if name == "always":
            reference = loss
        elif name in EFFORTS:
            difference = (loss - reference).mean(1)
            row["vs_always"] = dict(
                delta=difference.mean().item(), paired_se=(difference.std() / len(difference) ** 0.5).item()
            )
        results[name] = row
    return dict(
        nll=baseline.mean().item(), correct=int((expected == 0).sum()), targets=expected.numel(), results=results
    )


def run(args):
    path = args.output / "trial.json"
    rules = args.output / "rules.pt"
    if path.exists() or rules.exists():
        raise FileExistsError("Choose a fresh value trial")
    base, head, _, info = inputs(args)
    record = json.loads((args.output / "examples.json").read_bytes())
    if info != record["info"]:
        raise ValueError("Value examples belong to a different run")
    review = ValueReview(head).eval()
    model = ValueDecoder(base, review)
    splits = record["splits"]
    scale = fit(review, load_examples(args.output, "fit", splits["fit"]))
    save_atomic(rules, dict(info=info, rules=review.rules.state_dict(), scale=scale))
    report = dict(
        **record, scale=scale, parameters=sum(p.numel() for p in model.parameters()), rules=digest(rules), evaluation={}
    )
    for name in ("first", "repeat"):
        result = evaluate(review, load_examples(args.output, name, splits[name]), scale)
        report["evaluation"][name] = result
        print(info["seed"], name, {k: round(v["delta"], 6) for k, v in result["results"].items()}, flush=True)
    atomic_json(path, report)


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
