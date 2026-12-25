"""Generate two plans from a Korean story, then evaluate the actual continuations."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from haru.architecture.story_pointer import copy_distribution
from haru.architecture.story_writer import EndingJudge, StoryWriter
from haru.goal_focus import GoalFocus
from haru.goal_memory import GoalMemory, PairedGoals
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


def load_heads(path, inputs, binding, *, task_prefixes=False, focus=None):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if state["binding"] != binding:
        raise ValueError("The writer needs its original decoder, pointer and tokenizer")
    if not state["tokens"] or max(state["tokens"]) > inputs.model.cfg.vocab:
        raise ValueError("Writer token outside the decoder vocabulary")
    writer = StoryWriter(inputs.model.cfg.width, state["tokens"], goal_only=state.get("goal_only", False))
    judge = EndingJudge(inputs.model.cfg.width)
    writer.load_state_dict(state["writer"])
    judge.load_state_dict(state["judge"])
    if "goal_pairs" in state:
        inputs.goal_memory = PairedGoals(state["goal_pairs"], task_prefixes=task_prefixes, focus=focus)
    elif task_prefixes or focus is not None:
        raise ValueError("Task prefixes and sentence focus require heads trained with goal pairs")
    else:
        inputs.goal_memory = GoalMemory(state["goals"]) if state.get("goals") else None
    return writer.eval().to(inputs.device), judge.eval().to(inputs.device)


def opening(inputs, request, cache, budget, prefix):
    """Write an actor greedily from all story words. Give up if no complete word wins."""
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
    prompt = inputs.ids(request.prompt)
    capacity = len(prompt) + budget - 1
    if budget < 1 or capacity > inputs.model.cfg.context:
        raise ValueError("Keep the full story and output budget inside the context")
    cache = inputs.model.new_cache(capacity=capacity)
    actor, prefix = opening(inputs, request, cache, budget, prompt)
    result = dict(actor=actor, endings=[], pick=None)
    if inputs.goal_memory:
        result["matched_goal"] = inputs.goal_memory.match(request.goal)
        if isinstance(inputs.goal_memory, PairedGoals) and result["matched_goal"] is None:
            result["declined"] = True
            return result
    if actor is None or prefix.size(1) >= budget:
        return result
    previous = prefix[:, -1:].expand(2, 1)
    context = inputs.context(request).expand(2, -1)
    plan = torch.tensor(plans, device=inputs.device)
    guard = ByteGuard(transitions, 2, inputs.device)
    ended = torch.zeros(2, dtype=torch.bool, device=inputs.device)
    state = None
    copy_id = inputs.model.cfg.vocab
    allow_copy = writer.token_ids[-1].item() == copy_id
    span = inputs.shared_word(request) if allow_copy else []
    pending = [[], []]
    marker = torch.ones(2, dtype=torch.bool, device=inputs.device)
    columns = []
    logps = []
    for step in range(prefix.size(1), budget):
        logits, hidden = cache.step(previous, return_hidden=True)
        observed = F.normalize(inputs.model.embedding(previous), dim=-1)
        if writer.goal_only:
            observed[marker] = 0
            marker.zero_()
        delta, updated = writer(hidden[:, None], observed, context, plan, state)
        if state is not None and any(pending):
            # Each remaining byte token advances the decoder but belongs to the same writing action.
            busy = torch.tensor([bool(q) for q in pending], device=inputs.device)
            updated = torch.where(busy[None, :, None], state, updated)
        state = updated
        if allow_copy:
            logits = F.pad(logits, (0, 1))
        logits = writer.combine(logits, delta[:, 0])
        logits[:, inputs.pad] = -torch.inf
        guard.mask(logits[:, :copy_id], budget - step - 1, inputs.eos)
        if allow_copy:
            if not span or len(span) > budget - step:
                logits[:, copy_id] = -torch.inf
            logits[guard.states != 0, copy_id] = -torch.inf
        score, token = logits.log_softmax(-1).max(1)
        if span:
            for i, action in enumerate(token.tolist()):
                if pending[i]:
                    token[i] = pending[i].pop(0)
                    score[i] = 0
                    marker[i] = not pending[i]
                elif action == copy_id:
                    token[i] = span[0]
                    pending[i] = span[1:]
                    marker[i] = not pending[i]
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
    p.add_argument("--task-prefixes", action="store_true", help="Match tasks only at Korean word starts")
    p.add_argument("--focus", type=Path, help="Read sentence scores from an optional JSON file")
    args = p.parse_args()
    inputs, binding = load_inputs(args)
    focus = GoalFocus(json.loads(args.focus.read_bytes())) if args.focus else None
    writer, judge = load_heads(args.heads, inputs, binding, task_prefixes=args.task_prefixes, focus=focus)
    result = compose(inputs, writer, judge, Request(args.goal, args.story), utf8_table(inputs.tokenizer))
    print(json.dumps(result, ensure_ascii=False, indent=2))
