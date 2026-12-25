"""Distill a frozen teacher into a smaller, nested byte-level BPE vocabulary."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from haru.story_batches import trim_right


def expansion(student, teacher):
    """Undo only the merges that the student never learned."""
    for key in ("normalizer", "pre_tokenizer", "decoder", "added_tokens"):
        if student[key] != teacher[key]:
            raise ValueError("The tokenizer rules differ")
    small, large = student["model"], teacher["model"]
    size = len(small["vocab"])
    if (
        small["type"] != "BPE"
        or large["type"] != "BPE"
        or small["merges"] != large["merges"][: len(small["merges"])]
        or any(large["vocab"].get(k) != v for k, v in small["vocab"].items())
    ):
        raise ValueError("The teacher must extend the student BPE in the same order")
    parts = [[i] for i in range(size)]
    vocab = large["vocab"]
    for left, right in large["merges"][len(small["merges"]) :]:
        if vocab[left + right] != len(parts):
            raise ValueError("Unexpected BPE merge order")
        parts.append(parts[vocab[left]] + parts[vocab[right]])
    if len(parts) != len(vocab):
        raise ValueError("Missing teacher token")
    return parts


def complete_rows(rows):
    """Index one-window documents by document number. Mark split stories as unavailable."""
    ends = np.empty(len(rows), dtype=bool)
    for i in range(0, len(rows), 4096):
        ends[i : i + 4096] = np.any(rows[i : i + 4096] == 1, axis=1)
    if not ends[-1]:
        raise ValueError("Incomplete final story")
    last = np.flatnonzero(ends)
    return np.where(np.diff(last, prepend=-1) == 1, last, -1)


def row_map(student, teacher, parts, block=4096):
    """Prove token alignment for each complete story before using any teacher predictions."""
    left, right = complete_rows(student), complete_rows(teacher)
    if len(left) != len(right):
        raise ValueError("Different document counts")
    use = (left >= 0) & (right >= 0)
    mapping = np.full(len(student), -1, dtype=np.int32)
    mapping[left[use]] = right[use]
    lengths = np.array(list(map(len, parts)), dtype=np.int32)
    starts = np.cumsum(lengths) - lengths
    flat = np.array([t for group in parts for t in group], dtype=np.uint16)
    for i in range(0, len(student), block):
        targets = mapping[i : i + block]
        keep = targets >= 0
        if not keep.any():
            continue
        s = student[i : i + block][keep]
        t = teacher[targets[keep]]
        n = (s > 0).sum(1)
        lengths_by_row = np.where(t > 0, lengths[t], 0).sum(1)
        if not np.array_equal(n, lengths_by_row):
            raise ValueError("Different expanded story lengths")
        tokens = t[t > 0]
        count = lengths[tokens]
        offset = np.cumsum(count) - count
        indices = np.repeat(starts[tokens] - offset, count) + np.arange(int(n.sum()))
        if not np.array_equal(flat[indices], s[s > 0]):
            raise ValueError("Different story tokens")
    return mapping


def projected_kl(student, teacher, first, temperature=2.0):
    """Sum the teacher probability of every token that starts with the same student token."""
    with torch.no_grad():
        probs = F.softmax(teacher.float() / temperature, dim=-1)
        target = probs.new_zeros(student.shape)
        target.scatter_add_(1, first.expand(len(probs), -1), probs)
    prediction = F.log_softmax(student.float() / temperature, dim=-1)
    return F.kl_div(prediction, target, reduction="sum") * temperature**2


class StoryDistillation:
    def __init__(self, teacher, student_rows, teacher_rows, parts, identity):
        self.teacher = teacher.eval().requires_grad_(False)
        self.device = teacher.embedding.weight.device
        self.mapping = row_map(student_rows, teacher_rows, parts)
        self.teacher_rows = teacher_rows
        self.lengths = np.array(list(map(len, parts)))
        self.first = torch.tensor([p[0] for p in parts], device=self.device)
        self.identity = dict(
            **identity,
            projection="nested-bpe-first-v1",
            temperature=2.0,
            weight=0.5,
            unpaired_windows=int((self.mapping < 0).sum()),
        )

    def teacher_batch(self, indices, counts):
        links = self.mapping[indices]
        paired = np.flatnonzero(links >= 0)
        if not len(paired):
            return None
        rows = self.teacher_rows[links[paired]]
        rows = trim_right(rows, (rows[:, 1:] > 0).sum(1))
        source = rows[:, :-1]
        r, c = np.nonzero(rows[:, 1:])
        # A token ending at student offset j predicts the next token at j+1.
        last = self.lengths[source].cumsum(1)[r, c] - 1
        pos = (np.cumsum(counts) - counts)[paired[r]] + last
        with torch.no_grad():
            ids = torch.tensor(source, dtype=torch.long, device=self.device)
            coord = tuple(torch.as_tensor(x, device=self.device) for x in (r, c))
            logits = self.teacher(ids, positions=coord)
        return logits, torch.as_tensor(pos, device=self.device)

    def backward(self, model, rows, indices, scaler, dtype):
        counts = (rows[:, 1:] > 0).sum(1)
        ids = torch.tensor(trim_right(rows, counts), dtype=torch.long, device=self.device)
        labels = ids[:, 1:]
        keep = labels != 0
        with torch.autocast("cuda", dtype=dtype, enabled=self.device.type == "cuda"):
            batch = self.teacher_batch(indices, counts)
            logits = model(ids[:, :-1], positions=keep)
            ce = F.cross_entropy(logits, labels[keep], reduction="none")
            total = ce.sum()
            if batch is not None:
                teacher, pos = batch
                kl = projected_kl(logits[pos], teacher, self.first)
                # The other positions keep the full supervised loss.
                total = total + 0.5 * (kl - ce[pos].sum())
            loss = total / len(ce)
        scaler.scale(loss).backward()
        return loss.detach()


def tokenizer_parts(student_root: Path, teacher_root: Path):
    return expansion(*(json.loads((root / "tokenizer.json").read_bytes()) for root in (student_root, teacher_root)))
