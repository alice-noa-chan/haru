"""Build shuffled English chains with a second, equally long distractor."""

import random
import re
from typing import NamedTuple

import torch
from torch.nn.utils.rnn import pad_sequence

TEST_WORDS = """Paris Rome York London Japan Spain China Africa Germany India Europe France Asia England Canada Italy
red blue green white black brown yellow gold silver tree lake bird king road river city school book shop stone glass
water air earth north south east west winter summer sun moon ice wood hill star paper fire sea heart dog cat car ship
name door light table house man woman""".split()
RELATIONS = (" leads to", " connects to", " goes to", " is followed by", " points to")
QUESTIONS = (
    (" Start at", ". The last stop is"),
    (" From", ", the final stop is"),
    (" Begin at", ". The destination is"),
)
HOPS = (1, 2, 3, 4, 6, 8)
MORE_RELATIONS = (" sends you to", " brings you to", " goes directly to", " is linked to", " has a path to")
MORE_QUESTIONS = (
    (" Go from", ". The final city is"),
    (" Start from", ". The last place is"),
    (" We begin at", ". The final answer is"),
    (" Starting at", ", the last stop is"),
)
FRESH = (" Our route starts at", ". The final point is")
TRANSFER = (" We leave from", ". The last location is")
NEGATIVE = (" is not linked to", " never goes to", " does not point to", " is far from")


LONG_POSITIVE = (
    " has a direct path to",
    " has a short link to",
    " has a clear route to",
    " has a path leading to",
    " has a connection that leads to",
    " is on the way to",
)
LONG_NEGATIVE = (
    " has no direct path to",
    " has no short link to",
    " has no clear route to",
    " does not have a path to",
    " is not on the way to",
    " does not go directly to",
)
BRIDGE = (" has a long bridge to", " has no long bridge to")


class Example(NamedTuple):
    ids: list
    edges: list
    query: int
    path: list


class Chains:
    def __init__(self, tok):
        self.tok = tok
        self.test = [tok.encode(" " + word).ids[0] for word in TEST_WORDS if len(tok.encode(" " + word).ids) == 1]
        if len(set(self.test)) < 18:
            raise ValueError("Need at least 18 distinct test nodes")
        self.test = sorted(set(self.test))
        self.train = [
            i
            for i in range(tok.get_vocab_size())
            if re.fullmatch(" [a-z]{4,8}", tok.decode([i]))
            and i not in self.test
            and tok.encode(tok.decode([i])).ids == [i]
        ]
        self.words = {
            s: tok.encode(s).ids
            for s in (
                "Routes:",
                ".",
                " takes you to",
                " Travel from",
                ". The final location is",
                " has a road to",
                " marks the way to",
                " does not lead to",
                " has a direct road leading to",
                " does not have a road to",
                " We begin our trip at",
                *NEGATIVE,
                *LONG_POSITIVE,
                *LONG_NEGATIVE,
                *BRIDGE,
                *TRANSFER,
                *FRESH,
                *MORE_RELATIONS,
                *[x for pair in MORE_QUESTIONS for x in pair],
                *RELATIONS,
                *[x for pair in QUESTIONS for x in pair],
            )
        }

    def pair(self, rng, hops, split, *, wording=None, longer=False):
        if (
            split
            not in (
                "train",
                "held",
                "verb",
                "question",
                "both",
                "broken",
                "fresh",
                "transfer",
                "negative",
                "denied",
                "road",
                "no_road",
                "bridge",
                "no_bridge",
                "choice",
            )
            or hops not in HOPS
        ):
            raise ValueError("Unknown chain split or length")
        if wording is not None and split != "train":
            raise ValueError("Only training examples can vary their wording")
        nodes = rng.sample(self.train if split in ("train", "negative") else self.test, 2 * (hops + 1))
        a, b = nodes[: hops + 1], nodes[hops + 1 :]
        relations = (" takes you to",) if split in ("verb", "both") else RELATIONS
        question = (
            (" Travel from", ". The final location is") if split in ("question", "both") else rng.choice(QUESTIONS)
        )
        edges = [(path[i], rng.choice(relations), path[i + 1]) for path in (a, b) for i in range(hops)]
        rng.shuffle(edges)
        if wording is not None:
            # Keep the graph and the order of every edge identical to the first trial.
            question = wording.choice((*QUESTIONS, *MORE_QUESTIONS))
            phrases = RELATIONS + MORE_RELATIONS + (LONG_POSITIVE if longer else ())
            edges = [(src, wording.choice(phrases), dst) for src, _, dst in edges]
        if split == "fresh":
            question = FRESH
            edges = [(src, " has a road to", dst) for src, _, dst in edges]
        if split == "transfer":
            question = TRANSFER
            edges = [(src, " marks the way to", dst) for src, _, dst in edges]
        if split in ("negative", "denied"):
            phrases = NEGATIVE + (LONG_NEGATIVE if longer else ())
            phrase = " does not lead to" if split == "denied" else rng.choice(phrases)
            edges = [(src, phrase, dst) for src, _, dst in edges]
        if split in ("bridge", "no_bridge"):
            phrase = BRIDGE[int(split == "no_bridge")]
            edges = [(src, phrase, dst) for src, _, dst in edges]
        if split == "choice":
            # Each source also names a destination that it cannot reach.
            edges = [(src, BRIDGE[j], path[i + 1]) for i, src in enumerate(a[:-1]) for j, path in enumerate((a, b))]
            rng.shuffle(edges)
        if split in ("road", "no_road"):
            question = (" We begin our trip at", ". The last stop is")
            phrase = " has a direct road leading to" if split == "road" else " does not have a road to"
            edges = [(src, phrase, dst) for src, _, dst in edges]
        for swap in (False, True):
            ids = list(self.words["Routes:"])
            labels = []
            for src, phrase, dst in edges:
                if swap and dst in (a[-1], b[-1]):
                    if split == "choice":
                        # Change only the two articles and leave every node in place.
                        phrase = BRIDGE[int(dst == a[-1])]
                    else:
                        dst = b[-1] if dst == a[-1] else a[-1]
                origin = len(ids)
                ids.extend([src, *self.words[phrase], dst])
                if phrase != BRIDGE[1]:
                    labels.append((len(ids) - 1, len(ids) - 1 - origin))
                ids.extend(self.words["."])
            ids.extend(self.words[question[0]])
            start = len(ids)
            ids.append(a[0] if split != "broken" else rng.choice([i for i in self.test if i not in nodes]))
            ids.extend(self.words[question[1]])
            path = [*a[1:-1], b[-1] if swap else a[-1]] if split != "broken" else []
            if split in ("negative", "denied", "no_road", "no_bridge"):
                yield Example(ids, [], len(ids) - 1 - start, [])
            else:
                yield Example(ids, labels, len(ids) - 1 - start, path)

    def cases(self, hops, split, count):
        seed = {
            "fresh": 1731,
            "transfer": 7112,
            "denied": 7113,
            "road": 8410,
            "no_road": 8410,
            "bridge": 9211,
            "no_bridge": 9211,
            "choice": 9413,
        }.get(split, 513)
        rng = random.Random(seed + hops)
        return [x for _ in range(count) for x in self.pair(rng, hops, split)]


def perturb(example, words, rng):
    """Replace some internal words while preserving all node and offset labels."""
    ids = example.ids.copy()
    for dest, distance in example.edges:
        if distance >= 4 and rng.random() < 0.5:
            ids[rng.randrange(dest - distance + 2, dest - 1)] = rng.choice(words)
    if example.query >= 4 and rng.random() < 0.5:
        ids[-2] = rng.choice(words)
    return example._replace(ids=ids)


def batch(examples):
    ids = pad_sequence([torch.tensor(x.ids) for x in examples], batch_first=True)
    last = torch.tensor([len(x.ids) - 1 for x in examples])
    edge = torch.zeros_like(ids)
    query = torch.zeros_like(ids)
    for i, ex in enumerate(examples):
        for position, offset in ex.edges:
            edge[i, position] = offset
        query[i, last[i]] = ex.query
    pad = torch.arange(ids.size(1)) > last[:, None]
    edge[pad] = query[pad] = -100
    return ids, last, edge, query
