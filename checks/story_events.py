"""Vary Korean sentence order, background events and changes of possession."""

from itertools import permutations


def varied_practice():
    people = "나비 다래 소미 도리 주아 재호".split()
    for i, (a, b) in enumerate(permutations(people, 2)):
        item = ("구슬", "수첩", "양말")[i % 3]
        extra = ("", " 비가 내렸어요.", " 토끼가 풀밭에서 뛰었어요. 구름이 지나갔어요.")[i % 3]
        for x, y in (("연두색", "자주색"), ("자주색", "연두색")):
            who, color = (a, x) if i % 2 else (b, y)
            if i % 4 < 2:
                story = f"{a}는 {x} {item}을 찾았어요. {b}는 {y} {item}을 찾았어요."
            else:
                story = f"{a}에게는 {x} {item}이 남았어요. {b}에게는 {y} {item}이 남았어요."
            yield f"{story}{extra} {who}의 물건 색은", color
        for give in (True, False):
            if i % 2:
                verb = "넘겨줬어요" if give else "넘겨주지 않았어요"
                event = f"{a}는 {b}한테 {item}을 {verb}."
            else:
                verb = "주었어요" if give else "주지 않았어요"
                event = f"{b}에게 {a}가 {item}을 {verb}."
            yield f"{a}가 {item}을 얻었어요. {event}{extra} 마지막으로 {item}을 챙긴 사람은", b if give else a


def challenge():
    """Change the queried person or the last transfer with a third character present."""
    names = ("채아", "시후", "여울이", "하늬")
    for i, (a, b, c) in enumerate(list(permutations(names, 3))[:12]):
        item = ("가위", "망치", "기차")[i % 3]
        story = f"{a}는 청록색 {item}를 만들었어요. {b}는 다홍색 {item}를 만들었어요. {c}가 박수를 쳤어요."
        yield "color", [f"{story} {who}의 작품 색은" for who in (a, b)], ["청록색", "다홍색"]
        yield (
            "holder",
            [
                f"{a}가 {b}에게 {item}를 보냈어요. {b}가 {c}에게 {item}를 {verb}. 지금 {item}를 소유한 친구는"
                for verb in ("넘기지 않았어요", "넘겼어요")
            ],
            [b, c],
        )
