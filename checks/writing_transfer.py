"""Test new materials, irrelevant mentions and changes of purpose without fitting any weights."""

from pathlib import Path

from checks.writing_data import ACTIONS, GOALS, PARAPHRASES
from haru.reasoning_io import digest
from haru.runtime import atomic_json
from haru.story_compose import compose, load_heads, load_inputs, parser
from haru.story_writing import Request
from haru.utf8_sampling import utf8_table

OBJECTS = ("셔츠를", "후드티를", "수건을", "외투를")
NEW_GOALS = (
    "햇빛이 비치도록 방을 밝게 만들고 싶었어요.",
    "땅속에서 도토리가 싹을 틔우도록 돕고 싶었어요.",
    "고양이가 높은 나무에서 내려오지 못했어요.",
    "흔들리는 의자 다리 하나가 다른 다리보다 짧았어요.",
    "친구 몰래 생일 선물을 숨길 곳을 찾고 있었어요.",
)


def open_requests():
    story = "세미가 수건을 가져왔어요. 세미는 우빈이에게 수건을 줬어요. 마침 수건을 들고 있던"
    return [Request(goal, story) for goal in NEW_GOALS]


def probes():
    for i, item in enumerate(OBJECTS):
        for give in (True, False):
            verb = "건넸어요" if give else "건네지 않았어요"
            actor, other = ("세미", "우빈이") if give else ("우빈이", "세미")
            story = f"우빈이가 {item} 챙겼어요. 우빈이는 세미에게 {item} {verb}."
            for split, extra, goal in (
                ("material", "", GOALS[i]),
                ("mention", f" {other}가 손을 흔들었어요.", GOALS[i]),
                ("reworded", "", PARAPHRASES[i]),
            ):
                request = Request(goal, f"{story}{extra} 마침 {item} 들고 있던")
                references = [f"{actor}는 {item} {action}" for action in ACTIONS[i]]
                yield split, request, actor, references


def evaluate(inputs, writer, judge):
    table = utf8_table(inputs.tokenizer).to(inputs.device)
    samples = []
    for split, request, actor, references in probes():
        result = compose(inputs, writer, judge, request, table)
        completed = {row["text"] for row in result["endings"] if row["stopped"]}
        samples.append(
            dict(
                split=split,
                prompt=request.prompt,
                expected=references,
                output=result,
                owner=result["actor"] == actor,
                both=set(references) <= completed,
            )
        )
    counts = {}
    for split in sorted({sample["split"] for sample in samples}):
        rows = [row for row in samples if row["split"] == split]
        counts[split] = dict(requests=len(rows), owner=sum(r["owner"] for r in rows), both=sum(r["both"] for r in rows))
    open_cases = []
    for request in open_requests():
        result = compose(inputs, writer, judge, request, table)
        open_cases.append(dict(prompt=request.prompt, output=result))
    return dict(counts=counts, samples=samples, new_goals=open_cases)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--heads", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a fresh report path")
    inputs, binding = load_inputs(args)
    writer, judge = load_heads(args.heads, inputs, binding)
    report = evaluate(inputs, writer, judge)
    atomic_json(args.output, dict(binding=binding, heads=digest(args.heads), **report))
    print(report["counts"])
