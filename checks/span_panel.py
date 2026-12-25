"""Fixed Korean transfer cases for measuring generated answers, including abstention controls."""

from checks.prompt_compare import PROMPTS


def marked(noun, endings):
    return noun + endings[int((ord(noun[-1]) - 0xAC00) % 28 == 0)]


def transfer():
    """Swap the facts while holding the request fixed. Alternate the position of the target."""
    for i, (a, b) in enumerate([("꽃병", "수첩"), ("손전등", "목걸이"), ("풍경화", "장화"), ("카메라", "머리띠")]):
        for x, y in ((a, b), (b, a)):
            j = i % 2
            expected, wrong = (x, y) if not j else (y, x)
            subject = ["다온", "은재"][j]
            location = ["남쪽", "북쪽"][j]
            yield (
                "direct",
                (
                    f"다온은 {marked(x, '을를')} 골랐고, 은재는 {marked(y, '을를')} 골랐답니다. "
                    f"한참 뒤에 종소리가 울렸어요. {marked(subject, '이가')} 고른 물건은"
                ),
                expected,
                wrong,
            )
            yield (
                "indirect",
                (
                    f"남쪽 창고에는 {x} 한 개가 남았어요. 북쪽 창고에는 {y} 한 개가 남았어요. "
                    f"길게 늘어진 그림자가 마당을 덮었어요. 경비원이 {location} 창고를 살폈어요. 그곳에서 발견한 물건은"
                ),
                expected,
                wrong,
            )
            yield (
                "revision",
                (
                    f"{subject}의 서랍에는 {wrong} 하나가 놓여 있었어요. "
                    f"{subject}의 서랍에는 이제 {expected} 하나만 남았어요. 날이 밝았어요. 지금 {subject}의 서랍에 있는 것은"
                ),
                expected,
                wrong,
            )


def controls():
    yield from PROMPTS
    yield "정원에는 우산이 있어요. 부엌에는 장갑이 있어요. 침실에 있는 것은"
    yield "다온은 꽃병을 골랐어요. 은재는 수첩을 골랐어요. 둘이 서로 웃은 이유는"
    yield "안개가 걷히고 호수가 보였어요. 멀리서 들려온 소리는"
    yield "서쪽 서랍에는 나침반이 없었어요. 서쪽 서랍에 있던 물건은"
    yield "수아는 사진을 찍었어요. 수아가 사진을 찍은 까닭은"
    yield "작은 가방에는 책이 있어요. 큰 가방에는 붓이 있어요. 가방에 있는 것은"
    yield "민재는 시계를 샀어요. 민재가 내일 할 일은"
    yield "바구니에는 모자가 있어요. 바구니가 바람에 날아가자"
