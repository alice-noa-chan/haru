"""Check whether a Korean story model changes its answer when one fact changes."""

import argparse
from collections import defaultdict
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.answer_scores import score_answers
from haru.context_generation import repeats
from haru.inference import generate_ids
from haru.profiles import STORY_PROFILES, load_profile
from haru.reasoning_io import load_base
from haru.runtime import atomic_json
from haru.v4_relations import encode_pair

# Each name ends in a vowel. Each object ends in a consonant.
SCENES = (
    ("지우", "보라", "공", "빨간", "파란"),
    ("아라", "민호", "가방", "노란", "초록"),
    ("유나", "소라", "인형", "하얀", "검은"),
    ("하루", "수지", "연필", "보라색", "주황색"),
)
DELAY = " 마당에 참새 두 마리가 내려앉았어요. 한 마리가 나뭇가지로 날아가자 다른 한 마리도 따라갔어요."


def cases():
    """The first answer fits the first prompt. The second answer fits its paired prompt."""
    for a, b, item, first, second in SCENES:
        for gap, extra in (("near", ""), ("delayed", DELAY)):
            for style in ("direct", "reworded"):
                if style == "direct":
                    colors = [
                        f"{a}는 {x} {item}을 골랐어요. {b}는 {y} {item}을 골랐어요.{extra} {a}가 고른 것은"
                        for x, y in [(first, second), (second, first)]
                    ]
                    owners = [
                        f"{a}가 {item}을 들고 있었어요. {a}는 {b}에게 {item}을 {verb}.{extra} 지금 {item}을 든 사람은"
                        for verb in ("주지 않았어요", "줬어요")
                    ]
                    doors = [
                        f"{a}가 문을 열었어요. {b}는 문을 {verb}.{extra} 지금 문은"
                        for verb in ("닫았어요", "닫지 않았어요")
                    ]
                else:
                    colors = [
                        f"{b}에게는 {y} {item}이 있었어요. {a}에게는 {x} {item}이 있었어요.{extra} {a}의 물건은"
                        for x, y in [(first, second), (second, first)]
                    ]
                    owners = [
                        f"{item}은 {a}의 손에 있었어요. {b}가 {item}을 달라고 하자 {a}는 {verb}.{extra} 이제 {item}을 가진 친구는"
                        for verb in ("그대로 들고 있었어요", "건네주었어요")
                    ]
                    doors = [
                        f"처음에 문은 열려 있었어요. {a}가 부탁하자 {b}는 문을 {verb}.{extra} 그 뒤에도 문은"
                        for verb in ("닫아 두었어요", "열어 두었어요")
                    ]
                yield gap, style, "color", colors, [f"{x} {item}이었어요." for x in (first, second)]
                yield gap, style, "holder", owners, [f"{name}예요." for name in (a, b)]
                yield gap, style, "state", doors, ["닫혀 있었어요.", "열려 있었어요."]


def summarize(scores):
    """Count a pair only when both answer margins are positive. A tie is a miss."""
    if not torch.isfinite(scores).all() or scores.ndim != 3 or scores.shape[1:] != (2, 2) or not len(scores):
        raise ValueError("Expected two finite answer scores for each of two prompts per pair")
    margins = scores[:, :, 0] - scores[:, :, 1]
    correct = torch.stack((margins[:, 0] > 0, margins[:, 1] < 0), dim=1)
    return dict(
        pairs=len(scores),
        correct=int(correct.sum()),
        strict=int(correct.all(1).sum()),
        ties=int((margins == 0).sum()),
        unchanged=int((margins[:, 0] * margins[:, 1] > 0).sum()),
    )


def score_cases(model, tokenizer, batch_size, *, questions_only=False):
    """Keep both candidate scores so small changes are visible even when the winner stays the same."""
    requests = []
    groups = defaultdict(list)
    for index, (gap, style, task, prompts, choices) in enumerate(cases()):
        for label in ("all", gap, style, task):
            groups[label].append(index)
        if questions_only:
            prompts = [question_only(prompt) for prompt in prompts]
            if prompts[0] != prompts[1]:
                raise ValueError("Both stories must end with the same question")
            prompts = prompts[:1]
        for ids, start in encode_pair(tokenizer, prompts, choices):
            if len(ids) - 1 > min(512, model.cfg.context):
                raise ValueError("The full story must fit without cropping the changed fact")
            requests.append((ids[:start], ids[start:]))
    raw = score_answers(model, requests, batch_size)
    means = [score / len(answer) for (score, _), (_, answer) in zip(raw, requests, strict=True)]
    scores = torch.tensor(means, dtype=torch.float64).reshape(-1, 1 if questions_only else 2, 2)
    return scores, groups


def question_only(prompt):
    story, _, question = prompt.rpartition(". ")
    if not story or not question.strip():
        raise ValueError("Expected a story followed by a question")
    return question


def evaluate(model, tokenizer, batch_size):
    scores, groups = score_cases(model, tokenizer, batch_size)
    return {label: summarize(scores[indices]) for label, indices in groups.items()}


def generate_samples(model, tokenizer):
    samples = []
    for a, b, item, _, _ in SCENES:
        prompt = f"{a}는 {item}을 상자에 넣고 뚜껑을 닫았어요. 잠시 뒤 {b}가 상자를 열어 보니"
        ids = generate_ids(model, tokenizer, prompt, 32)
        tail = ids[len(tokenizer.encode(prompt).ids) :]
        repeated, total = repeats(tail)
        samples.append(
            dict(
                prompt=prompt,
                continuation=tokenizer.decode(tail),
                tokens=len(tail),
                repeated=repeated,
                four_grams=total,
            )
        )
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--profile", choices=STORY_PROFILES, default="haru")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report path")
    model, _, binding = load_base(load_profile(args.profile), args.base, args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    scores = evaluate(model.eval(), tokenizer, args.batch)
    samples = generate_samples(model, tokenizer)
    atomic_json(args.output, dict(binding=binding, results=scores, samples=samples))
    print(scores)


if __name__ == "__main__":
    main()
