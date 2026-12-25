"""Test two story goals with the same box, a changed recipient and three kinds of examples."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base
from haru.runtime import atomic_json
from haru.story_ideas import compare, propose
from haru.story_reader import load_reader, rank
from haru.utf8_sampling import utf8_table

NAMES = ("가희", "준호")
GOALS = (
    "작은 단추들을 잃어버리지 않고 집까지 가져가야 했어요.",
    "인형극에서 인형을 움직이는 손을 관객에게서 숨겨야 했어요.",
)
EXAMPLES = {
    "none": "",
    "familiar": " 상자에는 물건을 담을 수 있어요.",
    "varied": " 상자는 북이나 모자나 작은 집이 될 수 있어요.",
}


def handoff(giver, recipient):
    return f"{giver}가 상자를 들고 있었어요. {giver}는 {recipient}에게 상자를 줬어요."


def prompts(story, owner, example):
    return [f"{story}{example} {owner}는 {goal} 그래서 {owner}는 상자를" for goal in GOALS]


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    model, _, binding = load_base(load_profile("haru"), args.base, args.tokenizer)
    model.eval()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    reader = load_reader(args.reader, binding)
    transitions = None if args.unrestricted_bytes else utf8_table(tokenizer)
    pad, eos = (tokenizer.token_to_id(t) for t in ("<pad>", "<eos>"))
    trials = []
    for index, (giver, recipient) in enumerate((NAMES, NAMES[::-1])):
        story = handoff(giver, recipient)
        question = story + " 이제 상자를 가진 친구는"
        choices = [f"{name}예요." for name in NAMES]
        scores = rank(model, tokenizer, reader, [(question, choices)])[0]
        if scores[0] == scores[1]:
            raise ValueError("The reader tied on the owner. Do not supply the correct answer.")
        owner = NAMES[int(scores.argmax())]
        for condition, example in EXAMPLES.items():
            pair = prompts(story, owner, example)
            for goal in range(2):
                seed = 730 + 2 * index + goal
                endings = propose(
                    model,
                    tokenizer.encode(pair[goal]).ids,
                    pad,
                    eos,
                    attempts=4,
                    steps=32,
                    seed=seed,
                    transitions=transitions,
                )
                report = compare(model, tokenizer, [pair[goal], pair[1 - goal]], endings)
                trials.append(
                    dict(
                        condition=condition,
                        goal=goal,
                        seed=seed,
                        prompt=pair[goal],
                        owner=owner,
                        expected_owner=recipient,
                        **report,
                    )
                )
    settings = dict(binding=binding, reader=digest(args.reader), steps=32, attempts=4, temperature=0.85, top_p=0.9)
    settings["valid_utf8"] = transitions is not None
    atomic_json(args.output, dict(settings=settings, trials=trials))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unrestricted-bytes", action="store_true", help="Run the original byte sampling control")
    for name in ("base", "tokenizer", "reader", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
