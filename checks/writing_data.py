"""Small controlled tasks about alternative uses of everyday fabrics."""

import random
from dataclasses import dataclass

from haru.story_writing import Example, Request

ITEMS = ("담요", "보자기", "스카프", "망토")
GOALS = (
    "햇빛이 너무 강해 눈을 뜨기 어려웠어요.",
    "도토리가 많아서 두 손으로 다 옮길 수 없었어요.",
    "새끼 고양이가 추워서 떨고 있었어요.",
    "의자가 딱딱해서 앉기 불편했어요.",
)
PARAPHRASES = (
    "눈부신 햇빛을 가릴 그늘이 필요했어요.",
    "주운 도토리를 한꺼번에 집으로 가져가야 했어요.",
    "추위에 떠는 아기 고양이를 따뜻하게 해 주고 싶었어요.",
    "딱딱한 의자에 오래 앉아 엉덩이가 아팠어요.",
)
ACTIONS = (
    ("머리 위로 펼쳐 그늘을 만들었어요.", "창문에 걸어 햇빛을 막았어요."),
    ("펼쳐 도토리를 담고 네 귀퉁이를 묶었어요.", "접어 작은 주머니를 만들어 도토리를 넣었어요."),
    ("고양이 몸에 감싸 주었어요.", "고양이 집 입구에 걸어 찬바람을 막았어요."),
    ("여러 번 접어 방석을 만들었어요.", "돌돌 말아 등받이에 덧댔어요."),
)


@dataclass(frozen=True)
class Scene:
    request: Request
    actor: str
    other: str
    item: int
    goal: int

    def answers(self):
        return [self.actor + body(self.item, self.goal, plan) for plan in range(2)]


def body(item, goal, plan):
    return f"는 {ITEMS[item]}를 {ACTIONS[goal][plan]}"


def scenes(split):
    if split not in ("practice", "familiar", "combination", "paraphrase"):
        raise ValueError("Unknown writing split")
    rng = random.Random(381)
    training = split == "practice"
    names = "나비 다래 소미 도리 주아 재호".split() if training else "서하 예나 태호 지유".split()
    for item, word in enumerate(ITEMS):
        for goal, problem in enumerate(GOALS):
            if (item == goal) != (split in ("combination", "paraphrase")):
                continue
            if split == "paraphrase":
                problem = PARAPHRASES[goal]
            a, b = rng.sample(names, 2)
            for give in (False, True):
                verb = "건넸어요" if give else "건네지 않았어요"
                story = f"{a}가 {word}를 챙겼어요. {a}는 {b}에게 {word}를 {verb}. 마침 {word}를 들고 있던"
                yield Scene(Request(problem, story), b if give else a, a if give else b, item, goal)


def demonstration(scene, plan):
    item, goal = scene.item, scene.goal
    correct = body(item, goal, plan)
    # Even the wrong endings used by the judge avoid reserved combinations during training.
    other = (goal + 1) % len(GOALS)
    if other == item:
        other = (other + 1) % len(GOALS)
    different = (item + 1) % len(ITEMS)
    if different == goal:
        different = (different + 1) % len(ITEMS)
    foils = (
        (scene.other, correct),
        (scene.actor, body(item, other, plan)),
        (scene.actor, body(different, goal, plan)),
    )
    return Example(scene.request, plan, scene.actor, correct, foils)


def practice():
    rows = [demonstration(scene, plan) for scene in scenes("practice") for plan in (0, 1)]
    random.Random(923).shuffle(rows)
    return rows


def check_split(tokenizer, train, held):
    prompts = {tuple(tokenizer.encode(row.request.prompt).ids) for row in train}
    bodies = {
        tuple(tokenizer.encode(text).ids) for row in train for _, text in [(row.actor, row.body), *row.alternatives]
    }
    for scene in held:
        if tuple(tokenizer.encode(scene.request.prompt).ids) in prompts:
            raise ValueError("A practice prompt reached evaluation")
        for plan in (0, 1):
            if tuple(tokenizer.encode(body(scene.item, scene.goal, plan)).ids) in bodies:
                raise ValueError("A reserved ending appeared in training")
