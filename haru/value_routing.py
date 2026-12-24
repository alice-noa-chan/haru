"""Is it useful to choose where the next review stage runs?"""

import json

import torch

from haru.architecture.value import DEPTHS, advance, signals
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.value_data import load_examples, parser
from haru.value_public import load_model
from haru.value_trial import realized


def compare_routes(cost, eligible, selected, width):
    """Compute the exact expectation of a uniform choice within each window."""
    if (selected & ~eligible).any():
        raise ValueError("Cannot continue a position that already stopped")
    costs = cost.double().view(-1, width)
    pool = eligible.view_as(costs)
    chosen = selected.view_as(costs)
    fraction = chosen.sum(1).double() / pool.sum(1).clamp_min(1)
    exhaustive = (costs * pool).mean(1)
    routed = (costs * chosen).mean(1)
    random = exhaustive * fraction
    gap = routed - random
    return dict(
        eligible=int(eligible.sum()),
        selected=int(selected.sum()),
        routed=routed.mean().item(),
        random=random.mean().item(),
        exhaustive=exhaustive.mean().item(),
        difference=gap.mean().item(),
        paired_se=(gap.std() / len(gap) ** 0.5).item(),
    )


@torch.inference_mode()
def measure(review, data, width=128):
    values, fields = data.values, data.fields
    change = torch.zeros_like(values)
    best = torch.zeros_like(data.old_loss)
    chosen = torch.zeros_like(values)
    eligible = torch.ones_like(best, dtype=torch.bool)
    selected = eligible
    results = {}
    start = 0
    for depth in DEPTHS:
        # Score all eligible alternatives offline to integrate over the random choice.
        change = advance(review.head, values, fields, change, start, depth)
        now, later = review.rules[str(depth)](signals(values, fields, change)).unbind(1)
        proposed = torch.where((now > best)[:, None], change, chosen)
        if start:
            cost = realized(chosen, data.target) - realized(proposed, data.target)
            row = compare_routes(cost, eligible, selected, width)
            previous = (values + chosen).argmax(1)
            current = (values + proposed).argmax(1)
            right = data.target == current
            was_right = data.target == previous
            row.update(
                changed=int((selected & (current != previous)).sum()),
                fixes=int((selected & right & ~was_right).sum()),
                lost=int((selected & ~right & was_right).sum()),
            )
            results[str(depth)] = row
        eligible = selected
        chosen = proposed
        best = torch.maximum(best, now)
        selected = eligible & (later > best)
        start = depth
    return results


def run(args):
    path = args.output / "routing.json"
    if path.exists():
        raise FileExistsError(path)
    model, _, info = load_model(args)
    trial = args.output / "trial.json"
    record = json.loads(trial.read_bytes())
    report = dict(info=info, trial=digest(trial), evaluation={})
    for name in ("first", "repeat"):
        data = load_examples(args.output, name, record["splits"][name])
        report["evaluation"][name] = measure(model.review, data)
        print(info["seed"], name, {k: round(v["difference"], 6) for k, v in report["evaluation"][name].items()})
    atomic_json(path, report)


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
