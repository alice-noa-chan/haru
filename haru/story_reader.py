"""Rank two candidate continuations using a frozen decoder and a saved story reader."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.answer_scores import score_answers
from haru.architecture.story_memory import StoryMemory
from haru.profiles import load_profile
from haru.reasoning_io import load_base
from haru.v4_relations import encode_pair


def load_reader(path, binding):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["binding"] != binding:
        raise ValueError("Use the original story checkpoint and tokenizer")
    reader = StoryMemory(saved["symbols"])
    reader.load_state_dict(saved["reader"])
    return reader.eval()


def dense_scores(model, tokenizer, questions):
    requests = []
    for prompt, choices in questions:
        if len(choices) != 2 or not all(choice.strip() for choice in choices) or choices[0] == choices[1]:
            raise ValueError("Give two different nonempty choices")
        for ids, start in encode_pair(tokenizer, [prompt], choices):
            if len(ids) - 1 > min(512, model.cfg.context):
                raise ValueError("The whole story and answer must fit")
            requests.append((ids[:start], ids[start:]))
    raw = score_answers(model, requests, 4)
    means = [score / len(answer) for (score, _), (_, answer) in zip(raw, requests, strict=True)]
    return torch.tensor(means, dtype=torch.float64).view(-1, 2)


@torch.inference_mode()
def rank(model, tokenizer, reader, questions):
    base = dense_scores(model, tokenizer, questions)
    return base + reader(*reader.prepare(questions)).cpu()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "reader"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--choices", nargs=2, required=True)
    args = parser.parse_args()
    model, _, binding = load_base(load_profile("haru"), args.base, args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    reader = load_reader(args.reader, binding)
    scores = rank(model.eval(), tokenizer, reader, [(args.prompt, args.choices)])
    for answer, score in zip(args.choices, scores[0], strict=True):
        print(answer, round(float(score), 5))
