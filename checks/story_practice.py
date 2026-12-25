"""Compare two losses on short Korean practice stories without changing the source checkpoint."""

import argparse
import random
from itertools import permutations
from pathlib import Path

import torch
from tokenizers import Tokenizer

from checks.story_quality import cases, summarize
from checks.story_response import measure
from haru.eval_reasoning import token_scores
from haru.fact_loss import encode_fact, fact_losses, fact_scores
from haru.profiles import load_profile
from haru.reasoning_io import load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows

STEPS = 24
LR = 0.0003
SEED = 751
WEIGHT = 4.0


def stories(*, held_out=False):
    """Use different names and objects for practice and the same-wording transfer check."""
    names = "나리 세아 우주 해리" if held_out else "수아 태오 두리 미나 재이 지호 하나 은우"
    objects = "풍선 수건" if held_out else "우산 컵 신발 장갑 모자끈 리본"
    colors = "분홍색 갈색 남색 회색" if held_out else "연두색 자주색 금색 은색 하늘색 밤색"
    rng = random.Random(SEED)
    roles = list(permutations(names.split(), 2))
    rng.shuffle(roles)
    for i, (a, b) in enumerate(roles[:STEPS]):
        item = rng.choice(objects.split())
        x, y = rng.sample(colors.split(), 2)
        who = a if i % 2 == 0 else b
        prompts = [
            f"{a}는 {u} {item}을 샀어요. {b}는 {v} {item}을 샀어요. {who}가 산 것은" for u, v in ((x, y), (y, x))
        ]
        choices = [f"{color} {item}이에요." for color in (x, y)]
        yield prompts, choices if who == a else choices[::-1]
        yield (
            [
                f"{a}가 {item}을 찾았어요. {a}는 {b}에게 {item}을 {verb}. 마지막에 {item}을 가진 사람은"
                for verb in ("주지 않고 간직했어요", "건네줬어요")
            ],
            [f"{a}입니다.", f"{b}입니다."],
        )
        if i % 2 == 0:
            start, verbs = "열었어요", ("닫았어요", "닫지 않았어요")
        else:
            start, verbs = "닫았어요", ("열지 않았어요", "열었어요")
        yield (
            [f"{a}가 창문을 {start}. 잠시 후 {b}가 창문을 {verb}. 그래서 창문은" for verb in verbs],
            ["닫힌 상태예요.", "열린 상태예요."],
        )


def batches(tokenizer, *, held_out=False):
    pairs = [encode_fact(tokenizer, prompts, choices) for prompts, choices in stories(held_out=held_out)]
    return [pairs[i : i + 3] for i in range(0, len(pairs), 3)]


def check_splits(tokenizer, practice, transfer):
    def prefixes(groups):
        return {tuple(prefix) for batch in groups for pair in batch for prefix, _ in pair}

    fixed = {tuple(tokenizer.encode(p).ids) for _, _, _, prompts, _ in cases() for p in prompts}
    train, valid = prefixes(practice), prefixes(transfer)
    if train & valid or (train | valid) & fixed:
        raise ValueError("Keep all evaluation prompts out of practice and separate from each other")


def train(model, practice, weight):
    model.train().requires_grad_(False)
    params = [block.qkv_gate.weight.requires_grad_(True) for block in model.blocks]
    optimizer = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.95), foreach=False)
    for batch in practice:
        optimizer.zero_grad(set_to_none=True)
        nll, rank = fact_losses(fact_scores(model, batch))
        (nll + weight * rank).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return sum(p.numel() for p in params)


@torch.inference_mode()
def evaluate(model, tokenizer, practice, transfer, valid, pad):
    model.eval()
    losses, _ = token_scores(model, valid, pad, {})
    report = dict(valid_nll=losses.double().mean().item(), targets=len(losses))
    for label, groups in (("practice", practice), ("transfer", transfer)):
        scores = torch.cat([fact_scores(model, group) for group in groups])
        nll, ranking = fact_losses(scores)
        report[label] = dict(**summarize(scores), nll=nll.item(), ranking=ranking.item())
    report["fixed"] = measure(model, tokenizer, 4)
    return report


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    profile = load_profile("haru")
    path = args.data / "tokenizer.json"
    model, identity, binding = load_base(profile, args.base, path)
    meta = load_sample(profile, args.data, identity)
    start = max(80, identity["eval_rows"])
    valid = read_rows(args.data, meta, "valid")[start : start + 16]
    if len(valid) != 16:
        raise ValueError("Need 16 more validation rows beyond the pilot checks")
    tokenizer = Tokenizer.from_file(str(path))
    practice, transfer = batches(tokenizer), batches(tokenizer, held_out=True)
    check_splits(tokenizer, practice, transfer)
    settings = dict(
        binding=binding,
        torch=str(torch.__version__),
        seed=SEED,
        steps=len(practice),
        lr=LR,
        ranking_weight=WEIGHT,
        valid_start=start,
        valid_rows=len(valid),
        hashes=identity["hashes"],
    )
    results = {}
    for name, weight in (("base", None), ("nll", 0.0), ("ranked", WEIGHT)):
        if weight is not None:
            model, _, current = load_base(profile, args.base, path)
            if current != binding:
                raise ValueError("The source checkpoint or tokenizer changed between runs")
            settings["trainable"] = train(model, practice, weight)
        report = evaluate(model, tokenizer, practice, transfer, valid, meta["pad_id"])
        results[name] = report
        print(name, report["valid_nll"], report["practice"], report["transfer"], report["fixed"]["all"], flush=True)
    atomic_json(args.output, dict(settings=settings, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
