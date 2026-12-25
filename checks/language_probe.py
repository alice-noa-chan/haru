"""Compare local vocabularies on short, original parallel story sentences."""

import argparse
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from haru.runtime import atomic_json

TRIPLES = (
    (
        "아이들은 비가 그치자 밖으로 나갔어요.",
        "The children went outside when the rain stopped.",
        "雨がやむと、子どもたちは外に出ました。",
    ),
    ("노란 우산은 누구의 것일까요?", "Who owns the yellow umbrella?", "黄色い傘は誰のものでしょうか。"),
    (
        "어제 만든 종이배가 강을 따라 떠내려갔어요.",
        "The paper boat we made yesterday floated down the river.",
        "昨日作った紙の船が川を流れていきました。",
    ),
    (
        "할머니는 창가에 작은 화분을 놓았어요.",
        "Grandma put a small flowerpot by the window.",
        "おばあさんは窓辺に小さな植木鉢を置きました。",
    ),
    (
        "달이 구름 뒤에 숨자 길이 어두워졌어요.",
        "The road went dark as the moon slipped behind a cloud.",
        "月が雲の後ろに隠れると、道が暗くなりました。",
    ),
    (
        "길을 잃은 고양이를 어떻게 도울 수 있을까요?",
        "How can we help the lost cat?",
        "迷子の猫をどうやって助けたらいいでしょうか。",
    ),
    (
        "친구가 오기 전에 빵을 반으로 나눴어요.",
        "I cut the bread in half before my friend arrived.",
        "友だちが来る前にパンを半分に切りました。",
    ),
    ("빨간 상자에는 아무것도 없었어요.", "There was nothing in the red box.", "赤い箱には何も入っていませんでした。"),
)


def probe(tokenizer, texts):
    lengths = []
    exact = 0
    for text in texts:
        ids = tokenizer.encode(text).ids
        exact += tokenizer.decode(ids) == text
        lengths.append(len(ids))
    return dict(sentences=len(lengths), exact=exact, tokens=sum(lengths), lengths=lengths)


def compare(roots):
    results = {}
    for key, root in roots.items():
        raw = (root / "tokenizer.json").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != json.loads((root / "manifest.json").read_bytes())["sha256"]["tokenizer.json"]:
            raise ValueError("Vocabulary changed")
        tokenizer = Tokenizer.from_str(raw.decode())
        scores = {
            lang: probe(tokenizer, texts)
            for lang, texts in zip(("ko", "en", "ja"), zip(*TRIPLES, strict=True), strict=True)
        }
        results[key] = dict(sha256=digest, vocab=tokenizer.get_vocab_size(), scores=scores)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = compare({"haru": Path("runs/haru-screened"), "sora": Path("runs/sora-100m-sample")})
    atomic_json(args.output, report)
    print(report)
