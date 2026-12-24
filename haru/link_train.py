"""Train a small link reader on shuffled routes and ordinary English prefixes."""

import argparse
import random
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.links import LinkDecoder, follow
from haru.link_data import Chains, Example, batch, perturb
from haru.profiles import load_profile
from haru.reasoning_io import load_base, load_sample
from haru.runtime import atomic_json
from haru.schedule_trial import checksum
from haru.train_reasoning import unused_rows
from haru.v4_pilot import read_rows, save_atomic


def loss(reader, examples, route):
    ids, last, edges, query = batch(examples)
    links, start = reader(ids)

    def local(scores, labels):
        weights = scores.new_ones(scores.size(-1))
        weights[0] = 0.1
        return F.cross_entropy(scores.transpose(1, 2), labels, weight=weights)

    objective = local(links, edges) + local(start, query)
    if not route:
        return objective
    # Supervise every intermediate node, then reward a stop at the real endpoint.
    depth = max(len(x.path) for x in examples)
    terms = []
    for step, (active, done) in enumerate(follow(ids, last, links, start, reader.vocab, depth), 1):
        for probs, final in ((active, False), (done, True)):
            eligible = [i for i, x in enumerate(examples) if len(x.path) >= step and (len(x.path) == step) == final]
            if eligible:
                gold = [examples[i].path[step - 1] for i in eligible]
                terms.append(-probs[eligible, gold].clamp_min(1e-12).log().mean())
    return objective + 0.2 * torch.stack(terms).mean()


def train(args):
    if args.longer and not (args.varied and args.robust):
        raise ValueError("Long phrases require varied wording and explicit negatives")
    if args.updates < 1 or args.output.exists():
        raise ValueError("Use a positive update count and a new folder")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    profile = load_profile("sora")
    tokenizer = args.data / "tokenizer.json"
    base, identity, binding = load_base(profile, args.base, tokenizer)
    meta = load_sample(profile, args.data, identity)
    rows = read_rows(args.data, meta, "train")
    order = unused_rows(identity, len(rows), args.updates * 8)
    chains = Chains(Tokenizer.from_file(str(tokenizer)))
    wording = random.Random(args.seed + 1000) if args.varied else None
    extra = random.Random(args.seed + 2000)
    model = LinkDecoder(base, kind=args.kind)
    reader = model.reader
    optimizer = torch.optim.AdamW(reader.parameters(), lr=0.003)
    history = {}
    for step, indices in enumerate(order.reshape(-1, 8), 1):
        examples = []
        for _ in range(12):
            examples.extend(chains.pair(rng, rng.randint(1, 4), "train", wording=wording, longer=args.longer))
        if args.robust:
            examples = [perturb(x, chains.train, extra) for x in examples]
            for _ in range(2):
                examples.extend(chains.pair(extra, extra.randint(1, 4), "negative", longer=args.longer))
        examples.extend(Example(row[:64].tolist(), [], 0, []) for row in rows[indices])
        optimizer.zero_grad(set_to_none=True)
        value = loss(reader, examples, args.route)
        value.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in (1, 32, 96, args.updates):
            history[str(step)] = value.item()
    settings = dict(
        binding=binding,
        seed=args.seed,
        updates=args.updates,
        route=args.route,
        varied=args.varied,
        robust=args.robust,
        kind=args.kind,
        longer=args.longer,
        order=checksum(order),
        parameters=sum(p.numel() for p in model.parameters()),
        history=history,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    save_atomic(args.output / "reader.pt", dict(binding=binding, reader=reader.state_dict(), kind=args.kind))
    atomic_json(args.output / "training.json", settings)
    print(settings)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "data", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seed", type=int, default=910)
    p.add_argument("--updates", type=int, default=256)
    p.add_argument("--route", action="store_true")
    p.add_argument("--kind", choices=("offset", "span"), default="offset")
    p.add_argument("--varied", action="store_true")
    p.add_argument("--longer", action="store_true", help="Mix in longer positive and negative relations")
    p.add_argument("--robust", action="store_true", help="Add word substitutions and explicit negative links")
    train(p.parse_args())
