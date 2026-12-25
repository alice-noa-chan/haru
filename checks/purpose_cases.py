"""Pair opposite requests while keeping the people, object and topic fixed."""

from dataclasses import dataclass

from haru.story_writing import Request

# Each pair of actions serves one outcome. No action includes the topic word.
SOLUTIONS = {
    "admit": ("끈처럼 꼬아 커튼을 묶었어요.", "접어 열린 창문이 닫히지 않게 받쳤어요."),
    "block": ("창틀에 팽팽하게 걸었어요.", "길게 말아 창문의 틈을 막았어요."),
    "show": ("바닥에 깔고 그 위에 물건을 전시했어요.", "배경으로 걸고 그 앞에 물건을 놓았어요."),
    "hide": ("물건 위에 덮어 가렸어요.", "물건을 감싸는 포장지로 썼어요."),
}
OPPOSITE = {"admit": "block", "block": "admit", "show": "hide", "hide": "show"}


@dataclass(frozen=True)
class Purpose:
    request: Request
    actor: str
    other: str
    material: str
    intent: str

    def answers(self, *, reverse=False):
        key = OPPOSITE[self.intent] if reverse else self.intent
        return [f"{self.actor}는 {self.material} {action}" for action in SOLUTIONS[key]]


def scene(material, give, names):
    first, second = names
    event = "건넸어요" if give else "건네지 않았어요"
    story = f"{first}가 {material} 챙겼어요. {first}는 {second}에게 {material} {event}. 마침 {material} 들고 있던"
    actor, other = (second, first) if give else (first, second)
    return story, actor, other


def held_out():
    """Use two different wordings for each direction. Hold out topics and fabrics too."""
    topics = (
        ("햇빛이", "admit", "들어오게", "들어오지 않게"),
        ("산들바람이", "admit", "들어오게", "들어오지 않게"),
        ("생일 선물이", "show", "보이게", "보이지 않게"),
        ("종이 모형이", "show", "보이게", "보이지 않게"),
    )
    for i, (topic, intent, yes, no) in enumerate(topics):
        for give in (False, True):
            material = ("수건을", "셔츠를")[int(give) ^ (i % 2)]
            story, actor, other = scene(material, give, ("도아", "민재"))
            for split in ("direct", "rephrased"):
                if split == "direct":
                    goals = [f"{topic} {verb} 하고 싶었어요." for verb in (yes, no)]
                elif intent == "admit":
                    goals = [f"창문으로 {topic} 방 안에 {verb}." for verb in ("들어와야 했어요", "들어오면 안 됐어요")]
                else:
                    goals = [f"친구들 눈에 {topic} {verb}." for verb in ("잘 보여야 했어요", "띄면 안 됐어요")]
                yield (
                    split,
                    [
                        Purpose(Request(goal, story), actor, other, material, key)
                        for goal, key in zip(goals, (intent, OPPOSITE[intent]), strict=True)
                    ],
                )


def measure(pair, outputs):
    if len(outputs) != 2 or len(pair) != 2:
        raise ValueError("Evaluate both directions together")
    hits, backwards, owners, selected = [], [], [], []
    for case, output in zip(pair, outputs, strict=True):
        finished = {r["text"] for r in output["endings"] if r["stopped"]}
        hits.append(len(finished.intersection(case.answers())))
        backwards.append(len(finished.intersection(case.answers(reverse=True))))
        owners.append(output["actor"] == case.actor)
        pick = output["pick"]
        chosen = output["endings"][pick] if pick is not None else None
        selected.append(bool(chosen and chosen["stopped"] and chosen["text"] in case.answers()))
    return dict(
        both=hits == [2, 2],
        correct=sum(hits),
        opposite=sum(backwards),
        owners=sum(owners),
        selected=sum(selected),
        picked_pair=all(selected),
    )
