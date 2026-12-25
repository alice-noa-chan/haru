"""Compare greedy Haru Large continuations with and without a trained span reader."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch

from checks.haru_family import Codec
from checks.prompt_compare import complete, probes, score_probes
from checks.span_panel import controls, fresh_questions, marked, transfer
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_review
from haru.runtime import atomic_json
from haru.span_fit import load_memory


def stress():
    """Try more than one relation per person and put the requested value before its key."""
    for a, b in [("수건", "비옷"), ("우표", "국화"), ("장미", "향수"), ("도넛", "케이크")]:
        for x, y in ((a, b), (b, a)):
            yield (
                "two_relations",
                (f"영미는 {marked(x, '을를')} 샀어요. 영미는 {marked(y, '을를')} 팔았어요. 영미가 산 것은"),
                x,
                y,
            )
            yield (
                "reversed",
                (f"{marked(x, '은는')} 유리장에 있어요. {marked(y, '은는')} 마루에 있어요. 유리장에 있는 것은"),
                x,
                y,
            )


def measure(rows, answers):
    grouped = defaultdict(list)
    for (group, _, target, foil), answer in zip(rows, answers, strict=True):
        text = answer["text"].strip()[:16]
        grouped[group].append(target in text and foil not in text)
    result = {}
    for key, hits in grouped.items():
        if len(hits) % 2:
            raise ValueError("Expected both orders of each fact pair")
        result[key] = dict(
            correct=sum(hits),
            total=len(hits),
            strict=sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True)),
            pairs=len(hits) // 2,
        )
    return result


def compare(models, memory, effort):
    original = list(probes())
    groups = list(transfer()) + list(stress())
    fresh = list(fresh_questions())
    prompts = [p for p, _, _ in original] + [p for _, p, _, _ in groups] + [p for p, _ in fresh] + list(controls())
    split = len(original) + len(groups)
    end = split + len(fresh)
    labels = [a for _, a, _ in original] + [a for _, _, a, _ in groups] + [a for _, a in fresh]
    outputs, counts = {}, {}
    for key, reader in (("base", None), ("memory", memory), ("short", memory)):
        rows = []
        for start in range(0, len(prompts), 24):
            rows.extend(
                complete(
                    "haru_large",
                    models,
                    prompts[start : start + 24],
                    effort,
                    12,
                    memory=reader,
                    short_answer=key == "short",
                )
            )
        outputs[key] = rows
        exact = [r["stop"] == "eos" and r["text"].strip() == label for r, label in zip(rows[:end], labels, strict=True)]
        counts[key] = dict(
            original=score_probes(rows[: len(original)]),
            **measure(groups, rows[len(original) : split]),
            exact=dict(diagnostics=sum(exact[:split]), total=split, fresh=sum(exact[split:]), fresh_total=len(fresh)),
        )
    counts["controls"] = dict(total=len(prompts) - end)
    for key in ("memory", "short"):
        counts["controls"][key + "_changed"] = sum(
            a != b for a, b in zip(outputs["base"][end:], outputs[key][end:], strict=True)
        )
    return counts, dict(prompts=prompts, labels=labels, outputs=outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review", type=Path, help="Also compare with one review pass")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report directory")
    torch.set_num_threads(2)
    codec = Codec("haru_large")
    base, _, binding = load_base(load_profile("haru_large"), Path("runs/haru_large-main/best.pt"), codec.path)
    memory = load_memory(args.memory, binding)
    review = load_review(base, binding, args.review).eval() if args.review else None
    models = base.eval(), review, codec, {}
    report = dict(
        base=binding["base_sha256"],
        tokenizer=binding["tokenizer_sha256"],
        memory=digest(args.memory),
        parameters=sum(p.numel() for p in memory.parameters()),
        limit=12,
        scores={},
    )
    if args.review:
        report["review"] = digest(args.review)
    args.output.mkdir(parents=True)
    for effort in ["none", "low"] if review else ["none"]:
        scores, details = compare(models, memory, effort)
        report["scores"][effort] = scores
        atomic_json(args.output / f"{effort}.json", details)
        atomic_json(args.output / "metrics.json", report)
        print(effort, scores, flush=True)


if __name__ == "__main__":
    main()
