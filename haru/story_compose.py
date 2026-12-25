"""Generate two plans from a Korean story, then evaluate the actual continuations."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.story_pointer import copy_distribution
from haru.architecture.story_writer import EndingJudge, StoryWriter
from haru.profiles import STORY_PROFILES, load_profile
from haru.reasoning_io import digest, load_base
from haru.story_copy import load_pointer
from haru.story_writing import Request, StoryInputs
from haru.utf8_sampling import ByteGuard, utf8_table


def load_inputs(args):
    base, _, binding = load_base(load_profile(args.profile), args.base, args.tokenizer)
    pointer = load_pointer(args.pointer, binding)
    inputs = StoryInputs(base.eval().to(args.device), Tokenizer.from_file(str(args.tokenizer)), pointer.to(args.device))
    return inputs, dict(**binding, pointer_sha256=digest(args.pointer))


def load_heads(path, inputs, binding):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["binding"] != binding:
        raise ValueError("The writer needs its original decoder, pointer and tokenizer")
    if max(state["tokens"]) >= inputs.model.cfg.vocab:
        raise ValueError("Writer token outside the decoder vocabulary")
    writer = StoryWriter(inputs.model.cfg.width, state["tokens"])
    judge = EndingJudge(inputs.model.cfg.width)
    writer.load_state_dict(state["writer"])
    judge.load_state_dict(state["judge"])
    return writer.eval().to(inputs.device), judge.eval().to(inputs.device)


def opening(inputs, request, cache, budget):
    """Write an actor greedily from all story words. Give up if no complete word wins."""
    prefix = inputs.ids(request.prompt)
    if budget < 1 or len(prefix) + budget - 1 > inputs.model.cfg.context:
        raise ValueError("Keep the full story and output budget inside the context")
    source, scores, _ = inputs.memory(request)
    ids = torch.tensor([prefix] * 2, device=inputs.device)
    history = ids[:1, :0]
    for step in range(min(budget, source.tokens.size(1))):
        logits = cache.step(ids)[:1]
        logits[:, inputs.pad] = -torch.inf
        probs = copy_distribution(logits, source.tokens, history, scores)
        token = probs.argmax(1, keepdim=True)
        history = torch.cat((history, token), 1)
        match = (source.tokens[:, : step + 1] == history).all(1)
        if not match.any():
            break
        best = scores.masked_fill(~match, -torch.inf).argmax()
        if step + 1 == source.tokens.size(1) or source.tokens[best, step + 1] < 0:
            return source.names[int(best)], history
        ids = token.expand(2, 1)
    return None, history


@torch.inference_mode()
def compose(inputs, writer, judge, request, transitions, *, budget=40, plans=(0, 1)):
    if len(plans) != 2 or any(p not in (0, 1) for p in plans):
        raise ValueError("Use two plan IDs in the range 0 to 1")
    cache = inputs.model.new_cache()
    actor, prefix = opening(inputs, request, cache, budget)
    result = dict(actor=actor, endings=[], pick=None)
    if actor is None or prefix.size(1) >= budget:
        return result
    previous = prefix[:, -1:].expand(2, 1)
    context = inputs.context(request).expand(2, -1)
    plan = torch.tensor(plans, device=inputs.device)
    guard = ByteGuard(transitions, 2, inputs.device)
    ended = torch.zeros(2, dtype=torch.bool, device=inputs.device)
    state = None
    columns = []
    logps = []
    for step in range(prefix.size(1), budget):
        logits, hidden = cache.step(previous, return_hidden=True)
        observed = F.normalize(inputs.model.embedding(previous), dim=-1)
        delta, state = writer(hidden[:, None], observed, context, plan, state)
        logits = writer.combine(logits, delta[:, 0])
        logits[:, inputs.pad] = -torch.inf
        guard.mask(logits, budget - step - 1, inputs.eos)
        score, token = logits.log_softmax(-1).max(1)
        token = token.masked_fill(ended, inputs.eos)
        guard.advance(token)
        columns.append(token)
        logps.append(score)
        ended |= token == inputs.eos
        if ended.all():
            break
        previous = token[:, None]
    outputs = torch.stack(columns, 1).tolist()
    likelihoods = torch.stack(logps, 1)
    candidates = []
    for i, row in enumerate(outputs):
        stop = row.index(inputs.eos) if inputs.eos in row else len(row)
        body = inputs.tokenizer.decode(row[:stop])
        result["endings"].append(
            dict(
                plan=plans[i],
                text=actor + body,
                stopped=stop < len(row),
                mean_logp=float(likelihoods[i, : stop + 1].mean()),
                score=None,
            )
        )
        if body.strip() and stop < len(row):
            candidates.append((i, (actor, body)))
    if candidates:
        features = inputs.judge_inputs(request, [pair for _, pair in candidates])
        scores = judge(*(feature[None] for feature in features))[0]
        for (i, _), score in zip(candidates, scores, strict=True):
            result["endings"][i]["score"] = float(score)
        result["pick"] = candidates[int(scores.argmax())][0]
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "tokenizer", "pointer"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--profile", choices=STORY_PROFILES, default="haru")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--heads", type=Path, required=True)
    p.add_argument("--story", required=True)
    p.add_argument("--goal", required=True)
    args = p.parse_args()
    inputs, binding = load_inputs(args)
    writer, judge = load_heads(args.heads, inputs, binding)
    result = compose(inputs, writer, judge, Request(args.goal, args.story), utf8_table(inputs.tokenizer))
    print(json.dumps(result, ensure_ascii=False, indent=2))
