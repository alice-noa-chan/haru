"""Check one practice batch and cached writing on a named Korean scale without updating weights."""

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from checks.writing_data import practice
from haru.architecture.story_pointer import StoryPointer
from haru.architecture.story_writer import EndingJudge, StoryWriter
from haru.profiles import STORY_PROFILES, load_profile, verify_profile_data
from haru.runtime import atomic_json
from haru.story_writing import StoryInputs, actions, teacher_batch
from haru.v4_pilot import verify_sample


def gradient_norm(module):
    total = 0.0
    for name, p in module.named_parameters():
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise ValueError(f"Missing or non-finite gradient at {name}")
        total += p.grad.double().square().sum().item()
    if not total:
        raise ValueError("All gradients were zero")
    return total**0.5


@torch.inference_mode()
def check_cache(inputs, writer, item, batch):
    """Replay a reference one writing action at a time, including multi-token copies."""
    hidden, previous, contexts, plans, _, labels = batch
    prompt = inputs.ids(item.request.prompt) + inputs.ids(" " + item.actor)
    span = inputs.shared_word(item.request)
    copy_id = inputs.model.cfg.vocab
    expected, _ = actions(inputs.ids(item.body), span, copy_id, inputs.eos)
    if copy_id not in expected or labels[0, : len(expected)].tolist() != expected:
        raise ValueError("The check needs a complete copy action in the first example")
    full, _ = writer(hidden, previous, contexts, plans)
    cache = inputs.model.new_cache()
    tokens, state = prompt, None
    errors = []
    for i, action in enumerate(expected):
        ids = torch.tensor([tokens], device=inputs.device)
        _, observed = cache.step(ids, return_hidden=True)
        last = F.normalize(inputs.model.embedding(ids[:, -1:]), dim=-1)
        if writer.goal_only and (i == 0 or expected[i - 1] == copy_id):
            last.zero_()
        torch.testing.assert_close(observed[0], hidden[0, i], atol=5e-5, rtol=1e-5)
        torch.testing.assert_close(last[0, 0], previous[0, i])
        delta, state = writer(observed[:, None], last, contexts[:1], plans[:1], state)
        torch.testing.assert_close(delta[0, 0], full[0, i], atol=5e-5, rtol=1e-5)
        errors.append(float((observed[0] - hidden[0, i]).abs().max()))
        tokens = span if action == copy_id else [action]
    return dict(steps=len(expected), positions=cache.length, copy_tokens=len(span), max_error=max(errors))


def check(model, tokenizer, examples):
    device = model.embedding.weight.device
    pointer = StoryPointer(["않", "못"], latest=True).to(device)
    inputs = StoryInputs(model.eval().requires_grad_(False), tokenizer, pointer)
    item = examples[0]
    sources = pointer.sources(item.request.story, tokenizer)
    logits = F.pad(pointer(sources.events), (0, 1))
    loss = -logits.log_softmax(0)[sources.names.index(item.actor)]
    loss.backward()
    tokens = {t for row in examples for t in inputs.ids(row.body)} | {inputs.eos, model.cfg.vocab}
    writer = StoryWriter(model.cfg.width, sorted(tokens), goal_only=True).to(device)
    # Nonzero test weights exercise the whole recurrent layer before any optimizer step.
    torch.nn.init.normal_(writer.output.weight, std=0.02)
    batch = teacher_batch(inputs, writer, examples)
    delta, _ = writer(*batch[:4])
    writer_loss = writer.loss(batch[4], delta, batch[5])
    writer_loss.backward()
    judge = EndingJudge(model.cfg.width).to(device)
    features = inputs.judge_inputs(item.request, [(item.actor, item.body), *item.alternatives])
    scores = judge(*(x[None] for x in features))[0]
    judge_loss = F.softplus(scores[1:] - scores[0]).mean()
    judge_loss.backward()
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("The frozen base received a gradient")
    if not torch.isfinite(torch.stack([loss, writer_loss, judge_loss])).all():
        raise ValueError("Non-finite head loss")
    heads = dict(pointer=pointer, writer=writer, judge=judge)
    return dict(
        base_parameters=sum(p.numel() for p in model.parameters()),
        head_parameters={k: sum(p.numel() for p in head.parameters()) for k, head in heads.items()},
        gradient_norms={k: gradient_norm(head) for k, head in heads.items()},
        cache=check_cache(inputs, writer, item, batch),
        optimizer_steps=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=STORY_PROFILES, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    profile = load_profile(args.profile)
    meta = json.loads((args.data / "manifest.json").read_bytes())
    hashes = verify_sample(args.data, meta)
    verify_profile_data(profile, meta, hashes)
    torch.manual_seed(1337)
    model = profile.build().to(args.device)
    tokenizer = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    examples = practice()

    # Prefer a long repeated word to exercise the cache across several pieces.
    def copy_length(row):
        word = row.request.shared_word
        return len(tokenizer.encode(" " + word).ids) if word else 0

    examples.sort(key=copy_length, reverse=True)
    result = check(model, tokenizer, [examples[0], examples[-1]])
    result.update(profile=args.profile, device=args.device, hashes=hashes, seed=1337, torch=str(torch.__version__))
    atomic_json(args.output, result)
    print(result)
