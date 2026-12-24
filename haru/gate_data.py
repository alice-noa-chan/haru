"""Build disjoint practice, calibration and evaluation examples for intervention decisions."""

import random
from itertools import combinations, permutations

import numpy as np

from haru.association_data import assignments
from haru.binding_data import TRAIN_NAMES, TRAIN_PLACES, Question
from haru.negative_probe import arithmetic, distraction
from haru.train_reasoning import unused_rows

NUMBERS = "zero one two three four five six seven eight nine".split()
NEW_ROLES = "captain owner prince queen king neighbor leader friend girl boy".split()
NEW_ITEMS = "flag bread boat clock bell coat phone wheel mirror plate bus fruit".split()


def practice(split):
    """Keep subjects and exact prompts separate when fitting the cutoff."""
    if split not in ("fit", "calibrate"):
        raise ValueError("Use fit or calibrate")
    train = split == "fit"
    names = TRAIN_NAMES[:8] if train else TRAIN_NAMES[8:]
    rng = random.Random(620 if train else 621)
    people = list(permutations(names, 2))
    items = list(combinations(TRAIN_PLACES, 2))
    for i, index in enumerate(rng.sample(range(len(people) * len(items)), 160 if train else 48)):
        a, b = people[index // len(items)]
        x, y = items[index % len(items)]
        for u, v in ((x, y), (y, x)):
            for subject, other, answer, wrong in ((a, b, u, v), (b, a, v, u)):
                start = f"On Monday {a} visited the {u}. Then {b} visited the {v}."
                form = i % 5
                if form == 0:
                    prompt = f"{start} The place visited by {subject} was the"
                elif form == 1:
                    prompt = f"{start} Later {other} went home. Before that, {subject} visited the"
                elif form == 2:
                    prompt = f"At the {u} we found {a}. At the {v} we found {b}. We found {subject} at the"
                elif form == 3:
                    prompt = f"{start} After lunch they exchanged places. Now {subject} is at the"
                    answer, wrong = wrong, answer
                else:
                    prompt = (
                        f"This morning {a} chose the {u} and {b} chose the {v}. Which place did {subject} choose? The"
                    )
                yield Question(prompt, answer, wrong)
    for name in names:
        for count in range(2, 9):
            for action, diff in (("found", 1), ("spent", -1)):
                prompt = (
                    f"At first {name} had {NUMBERS[count]} dollars. Then {name} {action} one dollar. Now {name} has"
                )
                yield Question(prompt, NUMBERS[count + diff], NUMBERS[count])


def fresh_cases(kind):
    """Test new roles and objects, including corrections that override an earlier fact."""
    if kind not in ("clean", "noise", "update", "swap"):
        raise ValueError("Unknown transfer case")
    rng = random.Random(3816)
    roles = list(permutations(NEW_ROLES, 2))
    objects = list(combinations(NEW_ITEMS, 2))
    for index in rng.sample(range(len(roles) * len(objects)), 48):
        a, b = roles[index // len(objects)]
        x, y = objects[index % len(objects)]
        for u, v in ((x, y), (y, x)):
            for person, other, right, wrong in ((a, b, u, v), (b, a, v, u)):
                start = f"The {a} selected the {u}. The {b} selected the {v}."
                if kind == "noise":
                    start += f" The {other} smiled at the camera."
                elif kind == "update":
                    start += f" The {person} changed the decision and selected the {wrong} instead."
                    right, wrong = wrong, right
                elif kind == "swap":
                    start += " They traded their selections with each other."
                    right, wrong = wrong, right
                yield Question(f"{start} The final selection of the {person} was the", right, wrong)


def synthetic_sets():
    return dict(
        fit=list(practice("fit")),
        calibrate=list(practice("calibrate")),
        original=list(assignments("objects", 48, 291)),
        irrelevant=list(distraction()),
        absent=list(arithmetic()),
        **{kind: list(fresh_cases(kind)) for kind in ("clean", "noise", "update", "swap")},
    )


def encode_cases(tok, questions):
    for case in questions:
        prefix = tok.encode(case.prompt).ids
        targets = []
        for text in (case.answer, case.alternative):
            full = tok.encode(case.prompt + " " + text).ids
            if full[:-1] != prefix:
                raise ValueError("Need a single token at a stable boundary")
            targets.append(full[-1])
        if targets[0] == targets[1]:
            raise ValueError("Answers must differ")
        yield prefix, targets


def english_indices(identity, train_size, valid_size):
    # Earlier exploratory fits reserved the first 4,984 post-pilot rows.
    order = unused_rows(identity, train_size, 5176)
    valid = np.random.default_rng(671).permutation(valid_size)
    if len(valid) < 1152:
        raise ValueError("Insufficient validation rows")
    return {"fit": order[4984:5112], "calibrate": order[5112:5176], "test": valid[1024:1152]}
