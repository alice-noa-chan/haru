"""Generate unedited Korean continuations with local Haru models and fixed review budgets."""

import argparse
import json
import sys
from pathlib import Path

import torch

from checks.haru_family import LEGACY, NAMES, Codec, load
from haru.architecture.reasoning import EFFORTS
from haru.inference import copy_plan, copy_scores
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_review
from haru.review_cache import ReviewCache
from haru.runtime import atomic_json

PROMPTS = [
    "비가 그친 뒤, 지우가 웅덩이를 들여다보니 하늘에는 없는 달이 물속에 떠 있었어요. 지우가 손가락으로 달을 톡 건드리자",
    "토끼는 강 건너에 있는 친구에게 생일 선물을 보내고 싶었어요. 다리도 배도 없었어요. 주머니에는 긴 실과 풍선 세 개가 있었어요. 토끼는",
    "하늘을 나는 게 꿈인 돌멩이에게 참새가 물었어요. “날개도 없는데 어떻게 날아갈 거야?” 돌멩이가 대답했어요.",
    "유나는 동생이 돌아올 때까지 마지막 딸기를 먹지 않기로 약속했어요. 달콤한 냄새가 났지만 유나는",
]
PAIRS = [("연필", "단추"), ("인형", "거울"), ("사과", "바나나"), ("구슬", "열쇠"), ("모자", "양말"), ("지우개", "리본")]


def probes():
    for gap in ("", " 그때 창밖의 참새 두 마리가 나뭇가지로 날아갔어요."):
        for a, b in PAIRS:
            for left, right in ((a, b), (b, a)):
                prompt = f"빨간 상자에는 {left} 하나가 있고, 파란 상자에는 {right} 하나가 있어요.{gap} 지우가 빨간 상자를 열었어요. 그 안에 있던 것은"
                yield prompt, left, right


def score_probes(outputs):
    hits = []
    for row, (_, target, distractor) in zip(outputs, probes(), strict=True):
        text = row["text"].strip()[:16]
        hits.append(target in text and distractor not in text)
    return dict(
        correct=sum(hits),
        total=len(hits),
        strict=sum(a and b for a, b in zip(hits[::2], hits[1::2], strict=True)),
        pairs=len(hits) // 2,
    )


def display(name, effort, prompts, entry):
    lines = [f"[{name} / {effort} / {entry['passes']} extra passes]"]
    for prompt, row in zip(prompts, entry["stories"], strict=True):
        lines.extend([f"> {prompt}", row["text"], f"({row['tokens']} tokens, {row['stop']})"])
    if "recall" in entry:
        score = entry["recall"]
        lines.append(f"Mentions {score['correct']}/{score['total']} · Both variants {score['strict']}/{score['pairs']}")
    return "\n".join(lines)


def prepare(name, reviewed):
    codec = Codec(name)
    if name in LEGACY:
        model, weights = load(name)
        return model, None, codec, dict(weights=digest(weights))
    folder = {"haru_student": "haru-student", "haru_large_epoch3": "haru_large-epoch3"}.get(name, name + "-main")
    profile = load_profile("haru_large" if name in ("haru_large", "haru_large_epoch3") else "haru")
    base, identity, binding = load_base(profile, Path("runs") / folder / "best.pt", codec.path)
    if ("continuation" in identity) != (name == "haru_large_epoch3"):
        raise ValueError("Use the matching Large checkpoint")
    review = None
    info = dict(weights=binding["base_sha256"])
    if reviewed:
        path = Path("runs/prompt-review") / name / "review.pt"
        review = load_review(base, binding, path).eval()
        info.update(reviewer=digest(path), training=torch.load(path, map_location="cpu", weights_only=True)["training"])
    return base.eval(), review, codec, info


@torch.inference_mode()
def complete(name, models, prompts, effort, limit, *, memory=None, short_answer=False):
    """Prefill the shared length and feed remaining prompt tokens before starting each answer."""
    model, review, codec, _ = models
    if not prompts or limit < 1 or effort not in EFFORTS:
        raise ValueError("Specify prompts, a positive length and a supported effort")
    if effort != "none" and review is None:
        raise ValueError("Positive effort needs a matching v4 reviewer")
    prefixes = [codec.encode(p) for p in prompts]
    legacy = name in LEGACY
    if memory is not None and legacy:
        raise ValueError("Span memory requires a current Haru decoder")
    if short_answer and memory is None:
        raise ValueError("Short answers require span memory")
    eos = codec.tok.eos_id if legacy else 1
    if any(not p.strip() or not seq or 0 in seq or eos in seq for p, seq in zip(prompts, prefixes, strict=True)):
        raise ValueError("Use a nonempty prompt without pad or end tokens")
    start = min(map(len, prefixes))
    capacity = max(map(len, prefixes)) + limit - 1
    context = model.config.max_position_embeddings if legacy else model.cfg.context
    if capacity > context:
        raise ValueError("Shorten the prompt or output to fit the smallest context")
    plans = [copy_plan(memory, codec.tok, p, short_answer=short_answer) for p in prompts]
    cache = None
    if not legacy:
        cache = model.new_cache(capacity=capacity) if effort == "none" else ReviewCache(review, effort, capacity)
    dense_v3 = name.startswith("v3")
    past = None
    x = torch.tensor([s[:start] for s in prefixes])
    tails = [[] for _ in prompts]
    done = [False] * len(prompts)
    for i in range(start, capacity + 1):
        if cache is not None:
            scores = cache.step(x)
        else:
            result = model(x, past_key_values=past, use_cache=dense_v3, logits_to_keep=1)
            scores = result.logits[:, -1]
            past = result.past_key_values
        scores[:, 0] = -torch.inf
        next_ids = scores.argmax(-1).tolist()
        for j, token in enumerate(next_ids):
            if i < len(prefixes[j]):
                next_ids[j] = prefixes[j][i]
            elif not done[j] and len(tails[j]) < limit:
                if plans[j] is not None and len(tails[j]) < plans[j][0].size(1):
                    token = int(copy_scores(scores[j : j + 1], plans[j], tails[j]).argmax())
                    next_ids[j] = token
                if token == eos:
                    done[j] = True
                else:
                    tails[j].append(token)
        if all(stop or len(ids) >= limit for stop, ids in zip(done, tails, strict=True)):
            break
        new = torch.tensor(next_ids)[:, None]
        x = new if cache is not None or dense_v3 else torch.cat([x, new], dim=1)
    rows = []
    for prefix, tail, stop in zip(prefixes, tails, done, strict=True):
        raw = prefix[1:] if legacy else prefix
        beginning = codec.tok.decode(raw)
        full = codec.tok.decode(raw + tail)
        if not full.startswith(beginning):
            raise ValueError("Decoding changed the prefix")
        rows.append(dict(text=full[len(beginning) :], tokens=len(tail), stop="eos" if stop else "limit"))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=NAMES, default=["v3_student", "haru"])
    p.add_argument("--efforts", nargs="+", choices=EFFORTS, default=["none"])
    p.add_argument("--prompt", action="append")
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--probe", action="store_true")
    p.add_argument("--json-lines", action="store_true", help="Print each result as JSON instead of plain text")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("Choose a new output file")
    if not 1 <= args.max_new_tokens <= 256:
        p.error("Use between 1 and 256 new tokens")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(2)
    prompts = args.prompt or PROMPTS
    report = dict(prompts=prompts, max_new_tokens=args.max_new_tokens, decoding="greedy", models={})
    if args.probe:
        report["probes"] = list(probes())
    for name in args.models:
        efforts = ["none"] if name in LEGACY else args.efforts
        models = prepare(name, any(e != "none" for e in efforts))
        record = dict(**models[3], outputs={})
        report["models"][name] = record
        for effort in efforts:
            stories = complete(name, models, prompts, effort, args.max_new_tokens)
            entry = dict(passes=EFFORTS[effort], stories=stories)
            if args.probe:
                items = [s for s, _, _ in report["probes"]]
                entry["answers"] = complete(name, models, items, effort, 12)
                entry["recall"] = score_probes(entry["answers"])
            record["outputs"][effort] = entry
            if args.json_lines:
                print(
                    json.dumps(dict(model=name, effort=effort, prompts=prompts, **entry), ensure_ascii=False),
                    flush=True,
                )
            else:
                print(display(name, effort, prompts, entry), flush=True)
            if args.output:
                atomic_json(args.output, report)
        del models


if __name__ == "__main__":
    main()
