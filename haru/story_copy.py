"""Train and load the source word distribution for Korean continuation prompts."""

import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from haru.architecture.story_memory import vocabulary
from haru.architecture.story_pointer import StoryPointer
from haru.practice_batches import PracticeBatches


def pointer_batch(pointer, tokenizer, examples):
    rows, labels, counts = [], [], []
    for prompt, label in examples:
        source = pointer.sources(prompt, tokenizer)
        if label is not None and label not in source.names:
            raise ValueError(f"Missing source word in practice story: {label}")
        labels.append(0 if label is None else 1 + source.names.index(label))
        counts.append(len(source.names))
        rows.extend(source.events.unbind(0))
    events = pad_sequence(rows, batch_first=True)
    lengths = torch.tensor(list(map(len, rows)))
    targets = torch.tensor(labels)
    return events, lengths, counts, targets


def train_pointer(tokenizer, examples, steps, *, reduced=False, latest=False, stream=False):
    """Each label is a source word or None when the decoder should write freely."""
    if not examples or steps < 1:
        raise ValueError("Use labeled stories and at least one optimizer step")
    # Keep negation cues while hiding letters that can identify a practice template.
    symbols = ["않", "못"] if reduced else vocabulary(prompt for prompt, _ in examples)
    pointer = StoryPointer(symbols, latest=latest)
    batches = PracticeBatches(
        examples, 32 if stream else len(examples), lambda rows: pointer_batch(pointer, tokenizer, rows), stream=stream
    )
    optimizer = torch.optim.AdamW(pointer.parameters(), lr=0.02)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for (events, lengths, counts, targets), weight in batches:
            scores = pointer(events, lengths)
            padded = pad_sequence(scores.split(counts), batch_first=True, padding_value=-torch.inf)
            loss = F.cross_entropy(F.pad(padded, (1, 0)), targets)
            (weight * loss).backward()
        torch.nn.utils.clip_grad_norm_(pointer.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    return pointer.eval()


def load_pointer(path, binding):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["binding"] != binding:
        raise ValueError("Use the original Korean decoder and tokenizer for this pointer")
    pointer = StoryPointer(saved["symbols"], latest=saved.get("latest", False))
    pointer.load_state_dict(saved["pointer"])
    return pointer.eval()
