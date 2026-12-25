"""Prepare tokenized checks locally, score on GPU and decode only the small report locally."""

import argparse
import json
from pathlib import Path

import torch

from checks.scale_models import build
from haru.answer_scores import score_answers
from haru.runtime import atomic_json


def prepare(output):
    from tokenizers import Tokenizer

    from checks.scale_data import PROMPTS, TOKENIZER, VOCAB_HASH, digest
    from checks.story_quality import cases
    from haru.v4_relations import encode_pair

    if digest(TOKENIZER) != VOCAB_HASH:
        raise ValueError("Use the study vocabulary")
    tok = Tokenizer.from_file(str(TOKENIZER))
    requests = []
    for _, _, _, prompts, choices in cases():
        for ids, start in encode_pair(tok, prompts, choices):
            requests.append((ids[:start], ids[start:]))
    atomic_json(output, dict(vocab=VOCAB_HASH, requests=requests, prompts=[tok.encode(s).ids for s in PROMPTS]))


@torch.inference_mode()
def score(model, questions):
    raw = score_answers(model, questions["requests"], 16)
    means = [value / len(answer) for (value, _), (_, answer) in zip(raw, questions["requests"], strict=True)]
    tails = []
    for prefix in questions["prompts"]:
        tail = []
        for _ in range(32):
            ids = torch.tensor([prefix + tail], device=model.embedding.weight.device)
            logits = model(ids, positions=(slice(None), -1))
            token = 1 + int(logits[0, 1:].argmax())
            if token == 1:
                break
            tail.append(token)
        tails.append(tail)
    return dict(means=means, tails=tails)


def run(questions, folders):
    report = {}
    for folder in folders:
        state = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        if state["tokenizer_sha256"] != questions["vocab"] or state["completed"] != 128:
            raise ValueError("Unexpected tokenizer or final update")
        key = state["identity"]["product"]["profile"]
        model = build("100m" if key == "haru-100m" else key.removeprefix("study-"))
        model.load_state_dict(state["model"])
        report[folder.name] = score(model.eval().cuda(), questions)
        del model, state
    return report


def decode(raw):
    from tokenizers import Tokenizer

    from checks.scale_data import TOKENIZER
    from checks.story_quality import summarize
    from haru.context_generation import repeats

    tok = Tokenizer.from_file(str(TOKENIZER))
    result = {}
    for name, entry in raw.items():
        pairs = summarize(torch.tensor(entry["means"], dtype=torch.float64).reshape(-1, 2, 2))
        outputs = []
        for tail in entry["tails"]:
            repeated, total = repeats(tail)
            outputs.append(dict(text=tok.decode(tail), tokens=len(tail), repeated=repeated, four_grams=total))
        result[name] = dict(pairs=pairs, outputs=outputs)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "score", "decode"))
    p.add_argument("output", type=Path)
    p.add_argument("inputs", nargs="*", type=Path)
    args = p.parse_args()
    if args.action == "prepare":
        prepare(args.output)
    else:
        data = json.loads(args.inputs[0].read_bytes())
        atomic_json(args.output, run(data, args.inputs[1:]) if args.action == "score" else decode(data))
