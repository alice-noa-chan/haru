"""Train a small Korean span reader on synthetic facts without updating the decoder."""

import argparse
import random
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from haru.architecture.span_memory import SpanMemory, observations
from haru.profiles import STORY_PROFILES, load_profile
from haru.reasoning_io import load_base

ITEMS = ("장난감", "도장", "보석", "수박", "반지", "비누", "나비", "기차", "은빛 방패", "금빛 지팡이")
PEOPLE = ("보미", "혜리", "영수", "준서", "예나", "도윤", "은별")
PLACES = ("왼쪽 선반", "오른쪽 선반", "아래 칸", "위 칸", "옆방", "뒷마당", "교실")
ACTIONS = (("접었어요", "접은"), ("그렸어요", "그린"), ("읽었어요", "읽은"), ("찾았어요", "찾은"))


def marked(noun, pair):
    return noun + pair[int((ord(noun[-1]) - 0xAC00) % 28 == 0)]


def practice(seed, count):
    rng = random.Random(seed)
    for i in range(count):
        mode = i % 15
        if mode >= 10:
            x, y = rng.sample(ITEMS, 2)
            if mode == 10:
                a, b = rng.sample(PLACES, 2)
                yield f"{marked(x, '은는')} {a}에 있었어요. {marked(y, '은는')} {b}에 있었어요. {a}에 있던 것은", x
                continue
            name = rng.choice(PEOPLE)
            (first, q1), (second, q2), (_, missing_action) = rng.sample(ACTIONS, 3)
            selected = rng.randrange(2) if mode < 14 else 2
            question = [q1, q2, missing_action][selected]
            yield (
                f"{marked(name, '은는')} {marked(x, '을를')} {first}. "
                f"{marked(name, '은는')} {marked(y, '을를')} {second}. "
                f"{marked(name, '이가')} {question} 것은",
                [x, y, None][selected],
            )
            continue
        place = rng.choice([True, False])
        pool = PLACES if place else PEOPLE
        size = rng.randint(2, 4)
        *keys, missing = rng.sample(pool, size + 1)
        values = rng.sample(ITEMS, size + 1)
        selected = rng.randrange(size)
        key, answer = keys[selected], values[selected]

        def state(name, item, negative=False):
            if place:
                verb = "없었어요" if negative else "보였어요"
                value = marked(item, "이가") if rng.randrange(2) else item + " 하나가"
                return f"{name}에는 {value} {verb}"
            verb = "사지 않았어요" if negative else "샀어요"
            return f"{marked(name, '은는')} {marked(item, '을를')} {verb}"

        clauses = [state(k, v, mode == 4 and k == key) for k, v in zip(keys, values[:-1], strict=True)]
        if mode in (2, 8):
            answer = values[-1]
            clauses.append("이제 " + state(key, answer))
        if rng.randrange(2):
            clauses.append("어느새 시간이 흘렀어요")
        if mode in (3, 9):
            key = missing
        if mode in (1, 8, 9):
            if place:
                clauses.append(f"선생님이 {marked(key, '을를')} 확인했어요")
                question = "거기에 보인 것은"
            else:
                clauses.append(f"손님이 {marked(key, '을를')} 만났어요")
                question = "그 사람이 산 물품은"
        elif mode == 5:
            question = marked(key, "은는") + " 웃으며"
        elif mode == 6:
            question = "어떤 일이 일어났을까요"
        elif mode == 7:
            question = f"{key}의 이야기가 끝난 이유는"
        else:
            question = f"{key}에 보이는 물건은" if place else f"{marked(key, '이가')} 산 것은"
        prompt = rng.choice([". ", ", "]).join(clauses) + ". " + question
        yield prompt, answer if mode in (0, 1, 2, 8) else None


def train_memory(examples, steps, seed):
    features, targets = [], []
    for prompt, label in examples:
        names, rows = observations(prompt)
        if not rows or (label is not None and label not in names):
            raise ValueError(f"Missing practice evidence for {label!r} in {prompt}")
        features.append(torch.tensor(rows, dtype=torch.float32))
        targets.append(0 if label is None else 1 + names.index(label))
    if not features or steps < 1:
        raise ValueError("Provide practice data and at least one update")
    events = pad_sequence(features, batch_first=True)
    mask = torch.arange(events.size(1)) >= torch.tensor(list(map(len, features)))[:, None]
    labels = torch.tensor(targets)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        reader = SpanMemory()
        optimizer = torch.optim.AdamW(reader.parameters(), lr=0.025)
        for _ in range(steps):
            idx = torch.randint(len(features), (128,))
            scores = reader(events[idx]).masked_fill(mask[idx], -torch.inf)
            loss = F.cross_entropy(F.pad(scores, (1, 0)), labels[idx])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
    return reader.eval()


def load_memory(path, binding):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["binding"] != binding or saved["format"] != "span-memory-v2":
        raise ValueError("Use the matching Haru checkpoint, tokenizer and span memory format")
    reader = SpanMemory()
    reader.load_state_dict(saved["reader"])
    if not all(torch.isfinite(p).all() for p in reader.parameters()):
        raise ValueError("Nonfinite reader weights")
    return reader.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=STORY_PROFILES, default="haru_large")
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--examples", type=int, default=3200)
    parser.add_argument("--steps", type=int, default=400)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    torch.set_num_threads(2)
    base, _, binding = load_base(load_profile(args.profile), args.base, args.tokenizer)
    del base
    memory = train_memory(practice(args.seed, args.examples), args.steps, args.seed)
    training = dict(seed=args.seed, examples=args.examples, steps=args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        torch.save(dict(format="span-memory-v2", reader=memory.state_dict(), binding=binding, training=training), file)
    print(f"Saved {sum(p.numel() for p in memory.parameters())} trained parameters to {args.output}")


if __name__ == "__main__":
    main()
