"""Build paired count changes without using any public benchmark questions."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from haru.reasoning_io import digest
from haru.runtime import atomic_json

NUMBERS = "zero one two three four five six seven eight nine".split()
TRAIN_NAMES = "Sam Tina John Alex Kate Fred Bob Alice".split()
TEST_NAMES = "Mike Linda Peter Rose David Max Amy Lucy".split()
SEEN = (("found", "spent"), ("gained", "lost"))
UNSEEN = ("received", "gave away")


def varied_prompt(name, noun, number, verb, kind):
    if kind == 0:
        return f"Yesterday {name} had {number} {noun}. Today {name} {verb} one. Now {name} has"
    if kind == 1:
        return f"{name} started with {number} {noun}. Another player had six. {name} {verb} one. The new total for {name} is"
    if kind == 2:
        return f"Count the {noun}. {name} had {number} and then {verb} one. The result is"
    return f"There were {number} {noun} in the account. {name} {verb} one. The current balance is"


def prompts(split):
    if split not in ("fit", "familiar", "verbs", "noise", "digits", "two", "varied", "transfer"):
        raise ValueError("Unknown count split")
    training = split in ("fit", "varied")
    names = TRAIN_NAMES if training else TEST_NAMES
    nouns = ["tokens", "dollars", "credits", "points"] if training else ["coins"]
    events = SEEN if training else [SEEN[0] if split == "familiar" else UNSEEN]
    distance = 2 if split == "two" else 1
    for person, name in enumerate(names):
        for item, noun in enumerate(nouns):
            for event, pair in enumerate(events):
                for style in range(2 if training else 1):
                    kind = event * 2 + style
                    if split == "varied":
                        verbs = (*SEEN, ("won", "used"), ("earned", "dropped"))[(person + item + kind) % 4]
                    elif split == "transfer":
                        verbs = ("picked up", "handed over")
                    else:
                        verbs = pair
                    for n in range(1 + distance, 10 - distance):
                        for sign, verb in zip((1, -1), verbs, strict=True):
                            number = str(n) if split == "digits" else NUMBERS[n]
                            amount = "two coins" if distance == 2 else "one"
                            extra = " Someone else had four coins." if split == "noise" else ""
                            prompt = f"{name} had {number} {noun}.{extra} {name} {verb} {amount}. Now {name} has"
                            if style:
                                prompt = f"At first {name} held {number} {noun}. After {name} {verb} one, the total was"
                            if split == "varied":
                                prompt = varied_prompt(name, noun, number, verb, kind)
                            if split == "transfer":
                                prompt = f"{name} carried {number} marbles. During the game {name} {verb} one marble. How many does {name} hold? The answer is"
                            yield prompt, n, sign * distance


def encode(tok, split):
    values = list(map(str, range(1, 10))) if split == "digits" else NUMBERS[1:]
    choices = None
    records = []
    for prompt, n, delta in prompts(split):
        options = [tok.encode(prompt + " " + text).ids for text in values]
        ids = [seq[-1] for seq in options]
        if len(set(ids)) != len(values) or any(seq[:-1] != options[0][:-1] for seq in options):
            raise ValueError("Need one shared prefix and nine distinct final tokens")
        if choices is None:
            choices = ids
        if ids != choices:
            raise ValueError("Inconsistent number tokenization")
        records.append([options[0][:-1], n, delta])
    return dict(choices=choices, records=records)


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    tok = Tokenizer.from_file(str(args.tokenizer))
    splits = {name: encode(tok, name) for name in ("fit", "familiar", "verbs", "noise", "digits", "two")}
    if args.expanded:
        splits.update(varied=encode(tok, "varied"), transfer=encode(tok, "transfer"))
    seen = set()
    for data in splits.values():
        for ids, _, _ in data["records"]:
            if tuple(ids) in seen:
                raise ValueError("Repeated count prompt")
            seen.add(tuple(ids))
    atomic_json(args.output, dict(tokenizer=digest(args.tokenizer), splits=splits))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--expanded", action="store_true")
    run(p.parse_args())
