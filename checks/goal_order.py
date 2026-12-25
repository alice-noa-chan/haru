"""Reverse two intentions without changing the words in the request."""

from checks.purpose_cases import OPPOSITE, Purpose, scene
from haru.story_writing import Request


def pairs():
    topics = (
        ("별빛이", "admit", "들어오게", "들어오지 않게"),
        ("시원한 바람이", "admit", "들어오게", "들어오지 않게"),
        ("종이 인형이", "show", "보이게", "보이지 않게"),
        ("작은 조각상이", "show", "보이게", "보이지 않게"),
    )
    for i, (topic, key, yes, no) in enumerate(topics):
        for current_first in (False, True):
            give = bool(i % 2) ^ current_first
            fabric = ("수건을", "셔츠를")[int(current_first)]
            story, actor, other = scene(fabric, give, ("보라", "유미"))
            for split, current, old in (
                ("familiar", "지금은", "처음에는"),
                ("transfer", "지금 생각으로는", "처음 생각으로는"),
                ("unseen", "결국에는", "한때는"),
            ):
                pair = []
                for wanted, rejected, intent in ((yes, no, key), (no, yes, OPPOSITE[key])):
                    clauses = [
                        f"{current} {topic} {wanted} 하고 싶었어요.",
                        f"{old} {topic} {rejected} 하고 싶었어요.",
                    ]
                    if not current_first:
                        clauses.reverse()
                    pair.append(Purpose(Request(" ".join(clauses), story), actor, other, fabric, intent))
                yield split, pair
