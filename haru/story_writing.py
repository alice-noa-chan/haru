"""Shared inputs and supervised objectives for short Korean story continuations."""

import re
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from haru.architecture.story_memory import parts
from haru.architecture.story_writer import EndingJudge, StoryWriter
from haru.practice_batches import PracticeBatches


@dataclass(frozen=True)
class Request:
    goal: str
    story: str

    @property
    def prompt(self):
        return f"{self.goal} {self.story}"

    @property
    def shared_word(self):
        sentences, question = parts(self.story)
        earlier = set(re.findall(r"[가-힣]{2,}", " ".join(sentences)))
        common = earlier.intersection(re.findall(r"[가-힣]{2,}", question))
        return common.pop() if len(common) == 1 else None


@dataclass(frozen=True)
class Example:
    request: Request
    plan: int
    actor: str
    body: str
    alternatives: tuple[tuple[str, str], ...]


class StoryInputs:
    """Use the same frozen features for teacher forcing and cached decoding."""

    def __init__(self, model, tokenizer, pointer):
        if model.training or not model.cacheable or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Use a frozen dense base in evaluation mode")
        self.model = model
        self.tokenizer = tokenizer
        self.pointer = pointer
        self.goal_memory = None
        self.device = model.embedding.weight.device
        self.pad = tokenizer.token_to_id("<pad>")
        self.eos = tokenizer.token_to_id("<eos>")
        if None in (self.pad, self.eos) or self.pad == self.eos or tokenizer.get_vocab_size() != model.cfg.vocab:
            raise ValueError("Check tokenizer size, pad and EOS")

    def ids(self, text):
        ids = self.tokenizer.encode(text).ids
        if not text.strip() or not ids or self.pad in ids or self.eos in ids:
            raise ValueError("Use nonempty text without reserved tokens")
        return ids

    def vector(self, text):
        ids = torch.tensor(self.ids(text), device=self.device)
        return F.normalize(self.model.embedding(ids).mean(0), dim=0)

    def context(self, request):
        _, question = parts(request.story)
        match = self.goal_memory.match(request.goal) if self.goal_memory else None
        return torch.cat((self.vector(match or request.goal), self.vector(question)))

    def shared_word(self, request):
        """Offer a copy action only for an unambiguous word shared with the question."""
        word = request.shared_word
        return self.ids(" " + word) if word else []

    @torch.no_grad()
    def memory(self, request):
        source = self.pointer.sources(request.story, self.tokenizer)
        scores = self.pointer(source.events)
        weights = F.pad(scores, (0, 1)).softmax(0)
        return source, scores, dict(zip(source.names, weights[:-1], strict=True))

    def judge_inputs(self, request, proposals):
        _, _, weights = self.memory(request)
        actors, bodies = zip(*proposals, strict=True)
        actor_probs = torch.stack([weights.get(a, self.model.embedding.weight.new_zeros(())) for a in actors])
        return self.context(request), torch.stack([self.vector(b) for b in bodies]), actor_probs


def actions(tokens, span, copy_id, eos):
    """Map a copied span to one output action while retaining its true decoder positions."""
    labels, offsets = [], []
    i = 0
    while i < len(tokens):
        offsets.append(i)
        if span and tokens[i : i + len(span)] == span:
            labels.append(copy_id)
            i += len(span)
        else:
            labels.append(tokens[i])
            i += 1
    return labels + [eos], offsets + [len(tokens)]


@torch.no_grad()
def teacher_batch(inputs, writer, examples):
    """Cache only the states that predict the ending, including the stop token."""
    rows, targets, contexts, plans, columns = [], [], [], [], []
    copy_id = inputs.model.cfg.vocab
    allow_copy = writer.token_ids[-1].item() == copy_id
    for item in examples:
        prefix = inputs.ids(item.request.prompt) + inputs.ids(" " + item.actor)
        body = inputs.ids(item.body)
        if len(prefix) + len(body) > inputs.model.cfg.context:
            raise ValueError("Training requires the full prompt, actor and ending")
        rows.append(torch.tensor(prefix + body, device=inputs.device))
        span = inputs.shared_word(item.request) if allow_copy else []
        labels, offsets = actions(body, span, copy_id, inputs.eos)
        targets.append(torch.tensor(labels, device=inputs.device))
        columns.append(torch.tensor(offsets, device=inputs.device) + len(prefix) - 1)
        contexts.append(inputs.context(item.request))
        plans.append(item.plan)
    ids = pad_sequence(rows, batch_first=True, padding_value=inputs.pad)
    labels = pad_sequence(targets, batch_first=True, padding_value=-100)
    positions = pad_sequence(columns, batch_first=True)
    index = torch.arange(len(rows), device=inputs.device)[:, None], positions
    model = inputs.model
    hidden = model.norm(model.dense_states(ids)[index])
    previous = F.normalize(model.embedding(ids[index]), dim=-1)
    if writer.goal_only:
        # Use the same start and copy markers for all actor names and object lengths.
        previous[:, 0] = 0
        previous[:, 1:].masked_fill_((labels[:, :-1] == copy_id).unsqueeze(-1), 0)
    logits = F.linear(hidden, model.embedding.weight)
    compressed = writer.compress(F.pad(logits, (0, 1)) if allow_copy else logits)
    return hidden, previous, torch.stack(contexts), torch.tensor(plans, device=inputs.device), compressed, labels


@torch.no_grad()
def weakest_action(writer, blocks):
    """Measure all demonstrations at the same weights, without reading evaluation requests."""
    worst = []
    for (hidden, previous, context, plan, compressed, labels), _ in blocks:
        delta, _ = writer(hidden, previous, context, plan)
        worst.append(writer.loss(compressed, delta, labels, reduction="none").max())
    return float(torch.exp(-torch.stack(worst).max()))


def fit_writer(
    inputs, examples, *, steps, batch=8, copy_word=False, goal_only=False, stream=False, min_probability=None
):
    if not examples or min(batch, steps) < 1:
        raise ValueError("Use a positive budget and training examples")
    if min_probability is not None and not 0 < min_probability < 1:
        raise ValueError("Choose a minimum action probability between zero and one")
    output_ids = {token for item in examples for token in inputs.ids(item.body)}
    output_ids.add(inputs.eos)
    if copy_word:
        output_ids.add(inputs.model.cfg.vocab)
    writer = StoryWriter(inputs.model.cfg.width, sorted(output_ids), goal_only=goal_only).to(inputs.device)
    optimizer = torch.optim.AdamW(writer.parameters(), lr=0.008)
    blocks = PracticeBatches(examples, batch, lambda rows: teacher_batch(inputs, writer, rows), stream=stream)
    losses = []
    for step in range(steps):
        (hidden, previous, context, plan, compressed, labels), _ = blocks[step % len(blocks)]
        optimizer.zero_grad(set_to_none=True)
        delta, _ = writer(hidden, previous, context, plan)
        loss = writer.loss(compressed, delta, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if min_probability is not None and (step + 1) % (10 * len(blocks)) == 0:
            if weakest_action(writer, blocks) >= min_probability:
                break
    return writer.eval(), losses


def judge_batch(inputs, examples):
    rows = [inputs.judge_inputs(item.request, [(item.actor, item.body), *item.alternatives]) for item in examples]
    return tuple(torch.stack(column) for column in zip(*rows, strict=True))


def fit_judge(inputs, examples, *, steps, stream=False):
    """Rank the demonstrated ending above each wrong actor, goal or item."""
    if not examples or steps < 1 or any(not item.alternatives for item in examples):
        raise ValueError("Use at least one competing ending and a positive budget")
    if len({len(row.alternatives) for row in examples}) != 1:
        raise ValueError("Use the same number of alternatives for every example")
    judge = EndingJudge(inputs.model.cfg.width).to(inputs.device)
    optimizer = torch.optim.AdamW(judge.parameters(), lr=0.04)
    batches = PracticeBatches(
        examples, 8 if stream else len(examples), lambda rows: judge_batch(inputs, rows), stream=stream
    )
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for batch, weight in batches:
            scores = judge(*batch)
            loss = weight * F.softplus(scores[:, 1:] - scores[:, :1]).mean()
            loss.backward()
            total += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(judge.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(total)
    return judge.eval(), losses
