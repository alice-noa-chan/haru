"""Controlled English facts with balanced subjects and answer order."""

import random
from itertools import combinations, permutations
from typing import NamedTuple

TRAIN_NAMES = "John Peter James David Michael Robert Tim Sam George Bill Louis Mark".split()
TEST_NAMES = "Ben Leo Mary Paul Henry Alex Alice Ann Scott".split()
TRAIN_PLACES = "room house school bank garden market store church library shop station office river field road park town farm tree yard".split()
TEST_PLACES = "beach island hospital bridge forest lake hill village building mountain ship train".split()
SPLITS = ("practice", "familiar", "paraphrase", "distractor", "question_first")


class Question(NamedTuple):
    prompt: str
    answer: str
    alternative: str


def questions(split, count, seed=379):
    """Swap the two places and ask about both names in every four-row group."""
    if split not in SPLITS or count < 1:
        raise ValueError("Choose a known split and positive group count")
    rng = random.Random(seed)
    practice = split == "practice"
    names, places = (TRAIN_NAMES, TRAIN_PLACES) if practice else (TEST_NAMES, TEST_PLACES)
    roles = list(permutations(names, 2))
    locations = list(combinations(places, 2))
    # An unordered place pair already covers both directions in the four questions.
    for i, index in enumerate(rng.sample(range(len(roles) * len(locations)), count)):
        a, b = roles[index // len(locations)]
        x, y = locations[index % len(locations)]
        c = rng.choice([name for name in names if name not in (a, b)])
        z = rng.choice([place for place in places if place not in (x, y)])
        for u, v in ((x, y), (y, x)):
            for who, right, wrong in ((a, u, v), (b, v, u)):
                if split in ("practice", "familiar"):
                    if i % 2:
                        prompt = f"Today {a} went to the {u}. Then {b} went to the {v}. Where did {who} go? Answer:"
                    else:
                        prompt = f"Now {a} is at the {u} and {b} is at the {v}. The location of {who} is the"
                elif split == "question_first":
                    prompt = (
                        f"Where did {who} stop? First {a} stopped by the {u}. Later {b} stopped by the {v}. Answer:"
                    )
                else:
                    extra = f" Meanwhile {c} visited the {z}." if split == "distractor" else ""
                    prompt = f"Yesterday {a} visited the {u}.{extra} Yesterday {b} visited the {v}. The place visited by {who} was the"
                yield Question(prompt, right, wrong)


def encode_questions(tok, split, count):
    yield from encode_rows(tok, questions(split, count))


def encode_rows(tok, rows):
    for row in rows:
        prompt = tok.encode(row.prompt).ids
        options = []
        for answer in (row.answer, row.alternative):
            ids = tok.encode(row.prompt + " " + answer).ids
            if ids[:-1] != prompt:
                raise ValueError("The diagnostic needs single-token answers and stable boundaries")
            options.append(ids[-1])
        if len(set(options)) != 2 or not all(token in prompt for token in options):
            raise ValueError("Each answer must have a distinct source in the prompt")
        yield prompt, options
