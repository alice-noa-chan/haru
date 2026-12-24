"""Learn conditional odds on the original top two and score two new slices."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from haru.architecture.candidates import correction
from haru.architecture.duel import SOURCES, Duel, DuelDecoder, compare_pair
from haru.candidate_trial import collect
from haru.context_measure import summarize
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows, save_atomic
from haru.value_data import load_examples
from haru.value_trial import realized
from haru.width_data import parser
from haru.width_public import load_heads


def fit(data, source, epochs=4):
    inside = (data.target == 0) | (data.target == 1)
    if not inside.any():
        raise ValueError("Need training labels in the original top two")
    pair = data.fields[inside, :2]
    odds = data.values[inside, 1] - data.values[inside, 0]
    target = data.target[inside].float()
    torch.manual_seed(472)
    model = Duel(source)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.95))
    for _ in range(epochs):
        for idx in torch.randperm(len(target)).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(odds[idx] + model(pair[idx]), target[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
    return model.eval()


def edits(heads, wide, values, fields):
    change = correction(values, wide(fields)[0])
    yield "wide", change
    for source, head in heads.items():
        adjustment = head(fields)
        yield source, compare_pair(values, adjustment)
        if source == "combined":
            yield "merged", compare_pair(values, adjustment, change)


@torch.inference_mode()
def evaluate(heads, wide, data, width=128):
    gold = data.target.view(-1, width)
    baseline = data.old_loss.view_as(gold).double()
    seen = data.seen.view_as(gold)
    results = {}
    for name, change in edits(heads, wide, data.values, data.fields):
        count = change.size(1)
        target = data.target.masked_fill(data.target >= count, -1)
        loss = baseline - realized(change, target).view_as(gold).double()
        pred = (data.values[:, :count] + change).argmax(1).view_as(gold)
        row = summarize(loss, pred, baseline, torch.zeros_like(gold), gold, seen)
        row["second_wins"] = int((pred == 1).sum())
        results[name] = row
    return dict(
        targets=gold.numel(),
        correct=int((gold == 0).sum()),
        second=int((gold == 1).sum()),
        nll=baseline.mean().item(),
        results=results,
    )


def run(args):
    output = args.output / "duel.json"
    weights = args.output / "duel.pt"
    if output.exists() or weights.exists():
        raise FileExistsError("Choose a fresh comparison")
    profile = load_profile("sora")
    base, identity, binding = load_base(profile, args.base, args.data / "tokenizer.json")
    base.eval()
    wide = load_heads(args.output, binding)["combined_32"]
    valid = read_rows(args.data, load_sample(profile, args.data, identity), "valid")
    rows = np.random.default_rng(671).permutation(len(valid))[7552:7808]
    if len(rows) != 256 or valid.shape[1] < 129:
        raise ValueError("Need two new 128-row validation samples")
    trial = args.output / "trial.json"
    record = json.loads(trial.read_bytes())
    data = load_examples(args.output, "fit", record["splits"]["fit"])
    heads = {k: fit(data, k) for k in SOURCES}
    training = int(((data.target == 0) | (data.target == 1)).sum())
    del data
    info = dict(binding=binding, trial=digest(trial))
    save_atomic(weights, dict(info=info, heads={k: h.state_dict() for k, h in heads.items()}))
    report = dict(**info, train_pairs=training, weights=digest(weights), evaluation={})
    for name, extra in (("pair_parameters", None), ("merged_parameters", wide)):
        report[name] = sum(p.numel() for p in DuelDecoder(base, heads["combined"], extra).parameters())
    for name, sample in zip(("first", "repeat"), np.split(rows, 2), strict=True):
        data = collect(base, torch.tensor(valid[sample, :129], dtype=torch.long), count=32)
        result = evaluate(heads, wide, data)
        report["evaluation"][name] = dict(rows=checksum(sample), **result)
        print(
            identity["seed"],
            name,
            {k: (v["fixes"] - v["lost"], round(v["delta"], 6)) for k, v in result["results"].items()},
            flush=True,
        )
        del data
    atomic_json(output, report)


if __name__ == "__main__":
    run(parser(__doc__).parse_args())
