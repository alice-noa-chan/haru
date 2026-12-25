"""Practice both directions with the same topics, materials and people."""

import random

from checks.purpose_cases import OPPOSITE, SOLUTIONS, scene
from haru.story_writing import Example, Request

FABRICS = ("담요를", "보자기를", "스카프를", "망토를")


def goals():
    for topic in ("달빛이", "바람이"):
        yield "admit", f"{topic} 들어오게 하고 싶었어요."
        yield "block", f"{topic} 들어오지 않게 하고 싶었어요."
        yield "admit", f"열린 창으로 {topic} 들어와도 좋아요."
        yield "block", f"열린 창으로 {topic} 들어오면 안 돼요."
    for topic in ("그림이", "사진이"):
        yield "show", f"{topic} 보이게 하고 싶었어요."
        yield "hide", f"{topic} 보이지 않게 하고 싶었어요."
        yield "show", f"모두에게 {topic} 잘 보여야 해요."
        yield "hide", f"모두에게 {topic} 보이면 안 돼요."


def goal_pairs():
    by_key = {key: [] for key in SOLUTIONS}
    for key, text in goals():
        by_key[key].append(text)
    return [list(zip(by_key[key], by_key[OPPOSITE[key]], strict=True)) for key in ("admit", "show")]


def practice():
    rows = []
    for index, (key, goal) in enumerate(goals()):
        for give in (False, True):
            item = (index // 2 + 2 * int(give)) % len(FABRICS)
            fabric = FABRICS[item]
            different = FABRICS[(item + 1) % len(FABRICS)]
            story, actor, other = scene(fabric, give, ("다래", "지아"))
            for plan, action in enumerate(SOLUTIONS[key]):
                body = f"는 {fabric} {action}"
                foils = (
                    (other, body),
                    (actor, f"는 {fabric} {SOLUTIONS[OPPOSITE[key]][plan]}"),
                    (actor, f"는 {different} {action}"),
                )
                rows.append(Example(Request(goal, story), plan, actor, body, foils))
    random.Random(923).shuffle(rows)
    return rows


def check_split(tokenizer, rows, pairs):
    def ids(text):
        return tuple(tokenizer.encode(text).ids)

    goals_seen = {ids(row.request.goal) for row in rows}
    prompts = {ids(row.request.prompt) for row in rows}
    bodies = {ids(body) for row in rows for _, body in [(row.actor, row.body), *row.alternatives]}
    for _, pair in pairs:
        for case in pair:
            if ids(case.request.goal) in goals_seen or ids(case.request.prompt) in prompts:
                raise ValueError("A practice goal or prompt reached evaluation")
            if any(ids(answer.removeprefix(case.actor)) in bodies for answer in case.answers()):
                raise ValueError("A reserved ending appeared in practice")
