"""Generate a short continuation with a matched Haru or Sora pilot."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from tokenizers import Tokenizer

from haru.architecture import Decoder
from haru.architecture.reasoning import EFFORTS, PATHS, ReasoningDecoder
from haru.architecture.recurrence import ContextDecoder
from haru.architecture.story_pointer import copy_distribution
from haru.profiles import DENSE_PROFILES, PILOTS, STORY_PROFILES, load_profile
from haru.reasoning_io import load_base, load_head, load_peer_decoder, load_reader, load_review
from haru.review_cache import ReviewCache


def copy_plan(pointer, tokenizer, prompt, *, short_answer=False):
    if pointer is None:
        return None
    sources = pointer.sources(prompt, tokenizer)
    if sources is None:
        return None
    tokens = sources.tokens
    if short_answer:
        # Include the end token at each phrase's own boundary, before right padding.
        ends = (tokens >= 0).sum(1, keepdim=True)
        tokens = torch.nn.functional.pad(tokens, (0, 1), value=-1)
        tokens.scatter_(1, ends, tokenizer.token_to_id("<eos>"))
    return tokens, pointer(sources.events)


def copy_scores(logits, plan, generated):
    if plan is None or len(generated) >= plan[0].size(1):
        return logits
    tokens, scores = plan
    history = torch.tensor([generated], device=logits.device, dtype=torch.long)
    return copy_distribution(logits, tokens, history, scores)


def generation_precision(device):
    if device.type != "cuda":
        return nullcontext()
    # Half-precision inputs let SDPA select Flash Attention on supported GPUs.
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return torch.autocast("cuda", dtype=dtype)


def generate(model, tokenizer, prompt, max_new_tokens, *, use_cache=True, **options):
    ids = generate_ids(model, tokenizer, prompt, max_new_tokens, use_cache=use_cache, **options)
    return tokenizer.decode(ids)


@torch.inference_mode()
def generate_ids(
    model,
    tokenizer,
    prompt,
    max_new_tokens,
    *,
    use_cache=True,
    pointer=None,
    memory=None,
    short_answer=False,
    **options,
):
    """Return prompt and generated IDs before decoding can merge token boundaries."""
    ids = tokenizer.encode(prompt).ids
    pad = tokenizer.token_to_id("<pad>")
    eos = tokenizer.token_to_id("<eos>")
    if not ids or max_new_tokens < 1 or None in (pad, eos) or pad in ids:
        raise ValueError("Use a nonempty prompt without padding and a positive generation length")
    device = next(model.parameters()).device
    start = len(ids)
    if short_answer and memory is None:
        raise ValueError("Short answers require span memory")
    if pointer is not None and (memory is not None or options or not isinstance(model, Decoder)):
        raise ValueError("Use only one pointer with a plain decoder")
    if memory is not None and not isinstance(model, (Decoder, ReasoningDecoder)):
        raise ValueError("Use span memory with a dense decoder or its reviewer")
    if (pointer is not None or memory is not None) and start + max_new_tokens - 1 > model.cfg.context:
        raise ValueError("Use a complete prompt and output budget within the decoder context")
    plan = copy_plan(memory if memory is not None else pointer, tokenizer, prompt, short_answer=short_answer)
    cache = None
    if (
        use_cache
        and isinstance(model, ReasoningDecoder)
        and not model.training
        and model.base.cacheable
        and EFFORTS.get(options.get("effort"))
        and not options.get("adaptive")
        and len(ids) + max_new_tokens - 1 <= model.cfg.context
    ):
        cache = ReviewCache(model, options["effort"], len(ids) + max_new_tokens - 1, options.get("path", "hybrid"))
    if use_cache and not options and isinstance(model, Decoder) and model.cacheable and not model.training:
        if len(ids) < model.cfg.context and max_new_tokens > 1:
            # The last sampled token is returned without being fed back to the decoder.
            cache = model.new_cache(capacity=min(model.cfg.context, start + max_new_tokens - 1))
    with generation_precision(device):
        for step in range(max_new_tokens):
            # Cropping removes history from every layer. Recompute the exact rolling window.
            if cache is not None and cache.length == model.cfg.context:
                cache = None
            length = 1 if cache is not None and cache.length else model.cfg.context
            window = torch.tensor([ids[-length:]], device=device)
            if isinstance(model, ContextDecoder):
                options["generated"] = step
            logits = cache.step(window) if cache is not None else model(window, positions=(slice(None), -1), **options)
            logits[0, pad] = -torch.inf
            if plan is not None:
                logits = copy_scores(logits, plan, ids[start:])
            token = int(logits[0].argmax())
            if token == eos:
                break
            ids.append(token)
    return ids


def add_review_options(parser):
    parser.add_argument("--review", type=Path)
    parser.add_argument("--effort", choices=EFFORTS, default="none")
    parser.add_argument("--path", choices=PATHS, default="hybrid")
    parser.add_argument("--adaptive", action="store_true")


def review_options(parser, args):
    if getattr(args, "peer_router", None) and not getattr(args, "peer", None):
        parser.error("--peer-router requires the matching --peer folder")
    if getattr(args, "peer", None):
        if (
            args.profile != "sora"
            or args.review
            or getattr(args, "context_head", None)
            or getattr(args, "links", None)
            or args.adaptive
            or args.path != "hybrid"
        ):
            parser.error("Use --peer with Sora and one effort setting")
        return dict(effort=args.effort)
    if getattr(args, "context_head", None):
        if (
            args.profile != "sora"
            or args.review
            or getattr(args, "links", None)
            or args.adaptive
            or args.path != "hybrid"
        ):
            parser.error("Use --context-head with Sora and only an effort setting")
        return dict(effort=args.effort)
    if getattr(args, "links", None):
        if args.profile != "sora" or args.review or args.adaptive or args.path != "hybrid":
            parser.error("Use --links with Sora and only an effort setting")
        return dict(effort=args.effort)
    if args.effort != "none" and not args.review:
        parser.error("Positive effort requires trained --review weights")
    if args.adaptive and args.effort == "none":
        parser.error("Select a positive effort for adaptive stopping")
    if args.review:
        return dict(effort=args.effort, path=args.path, adaptive=args.adaptive)
    return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=DENSE_PROFILES, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    add_review_options(parser)
    parser.add_argument("--peer", type=Path, help="Folder containing the recurrent peer and its decision weights")
    parser.add_argument("--peer-router", type=Path, help="Choose zero or more passes up to the peer effort limit")
    parser.add_argument("--links", type=Path, help="Use an experimental Sora route reader")
    parser.add_argument("--story-pointer", type=Path, help="Use a trained first-word pointer with dense Haru")
    parser.add_argument("--span-memory", type=Path, help="Use a trained phrase reader with Korean Haru")
    parser.add_argument("--domain-adapter", type=Path, help="Apply the mixed Korean output adapter to plain Haru Large")
    parser.add_argument("--gate-update", type=Path, help="Use an experimental final attention gate on Korean Haru")
    parser.add_argument(
        "--short-answer", action="store_true", help="End after a confident span, otherwise generate normally"
    )
    parser.add_argument("--context-head", type=Path, help="Use a trained Sora context reviewer")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--no-cache", action="store_true", help="Recompute the full dense prefix at each step")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.profile not in (*PILOTS, "haru_large") and args.review:
        parser.error("Use a supported profile with matching review weights")
    options = review_options(parser, args)
    if args.story_pointer and (args.profile not in STORY_PROFILES or options):
        parser.error("Use the story pointer with a plain Korean decoder")
    if args.span_memory and (args.profile not in STORY_PROFILES or args.story_pointer):
        parser.error("Use span memory with Korean Haru and no other pointer")
    if args.short_answer and not args.span_memory:
        parser.error("--short-answer requires --span-memory")
    if args.domain_adapter and (args.profile != "haru_large" or options or args.story_pointer):
        parser.error("Use the domain adapter with plain Haru Large and no review or story pointer")
    if args.gate_update and (
        args.profile not in STORY_PROFILES or options or args.domain_adapter or args.story_pointer
    ):
        parser.error("Use the attention gate with a plain Korean decoder and no output adapter")
    profile = load_profile(args.profile)
    base, _, binding = load_base(profile, args.base, args.tokenizer)
    if args.gate_update:
        from haru.architecture.gate_update import load_gate_update

        base = load_gate_update(base, binding, args.gate_update)
    if args.domain_adapter:
        from haru.domain_adapter import attach_adapter

        base = attach_adapter(base, args.domain_adapter, binding)
    model = base
    if args.peer:
        model = load_peer_decoder(base, binding, args.peer)
        if args.peer_router:
            from haru.architecture.peer_route import RoutedPeer
            from haru.route_fit import load_router

            model = RoutedPeer(model, load_router(args.peer_router, binding, args.peer))
    if args.review:
        model = load_review(base, binding, args.review)
    if args.links:
        model = load_reader(base, binding, args.links)
    if args.context_head:
        model = ContextDecoder(base, load_head(args.context_head, binding))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.get_vocab_size() != profile.config.vocab:
        parser.error("Tokenizer vocabulary size differs from the profile")
    model.to(args.device).eval()
    if args.span_memory:
        from haru.span_fit import load_memory

        options["memory"] = load_memory(args.span_memory, binding).to(args.device)
        options["short_answer"] = args.short_answer
    if args.story_pointer:
        from haru.story_copy import load_pointer

        options["pointer"] = load_pointer(args.story_pointer, binding).to(args.device)
    print(generate(model, tokenizer, args.prompt, args.max_new_tokens, use_cache=not args.no_cache, **options))


if __name__ == "__main__":
    main()
