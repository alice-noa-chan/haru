"""Additional practice forms and transfer checks for a local association reader."""

import random
from itertools import combinations, permutations

from haru.binding_data import TRAIN_NAMES, TRAIN_PLACES, Question

ROLES = "teacher doctor child student cook father mother brother sister artist".split()
OBJECTS = (
    "ball hat cup pen stone flower bottle gift apple map key toy card bag letter box book camera watch ring".split()
)


def assignments(split, count, seed=871):
    if split not in ("varied", "objects", "reversed", "interruption") or count <= 0:
        raise ValueError("Choose an association split and a positive count")
    rng = random.Random(seed)
    training = split == "varied"
    names, items = (TRAIN_NAMES, TRAIN_PLACES) if training else (ROLES, OBJECTS)
    subjects = list(permutations(names, 2))
    values = list(combinations(items, 2))
    for i, index in enumerate(rng.sample(range(len(subjects) * len(values)), count)):
        a, b = subjects[index // len(values)]
        x, y = values[index % len(values)]
        for u, v in ((x, y), (y, x)):
            for who, right, wrong in ((a, u, v), (b, v, u)):
                if training:
                    prompt = (
                        f"Now {a} is at the {u} and {b} is at the {v}. The location of {who} is the",
                        f"Today {a} went to the {u}. Then {b} went to the {v}. Where did {who} go? Answer:",
                        f"Find {who}. We saw {a} near the {u}. We saw {b} near the {v}. Answer:",
                        f"Both left early. Mr {a} chose the {u}. Mr {b} chose the {v}. What did {who} choose? The",
                        f"At noon {a} reached the {u} while {b} reached the {v}. Report the destination of {who}:",
                        f"Which site for {who}? On Friday {a} ran to the {u} and {b} ran to the {v}. The site was the",
                    )[i % 6]
                elif split == "objects":
                    prompt = f"The {a} packed the {u}. The {b} packed the {v}. On the trip the {who} carried the"
                elif split == "reversed":
                    prompt = (
                        f"The {u} belonged to the {a}. The {v} belonged to the {b}. The item owned by the {who} was the"
                    )
                else:
                    prompt = f"The {a} packed the {u}. The {b} packed the {v}. They waited for the train in the rain. What did the {who} pack? The"
                yield Question(prompt, right, wrong)
