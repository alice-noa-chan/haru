"""Read a Korean story one sentence at a time and adjust candidate scores."""

import re

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


def parts(prompt):
    """The last fragment asks the question. Earlier sentences supply the evidence."""
    pieces = [s.strip() for s in re.split(r"[.!?]+", prompt) if s.strip()]
    if len(pieces) < 2:
        raise ValueError("Provide at least one sentence followed by a question")
    return pieces[:-1], pieces[-1]


def vocabulary(prompts):
    return sorted({c for prompt in prompts for sentence in parts(prompt)[0] for c in sentence if c.isalpha()})


def stems(text):
    # A short shared prefix survives many changes of Korean particles.
    return {word[:2] for word in re.findall(r"[가-힣]+", text) if len(word) >= 2}


def observations(prompt, answer, alphabet):
    sentences, question = parts(prompt)
    query = stems(question)
    features = torch.zeros(len(sentences), 4 + len(alphabet))
    for i, sentence in enumerate(sentences):
        words = re.findall(r"[가-힣]+", sentence)
        matching = [word for word in words if word[:2] in answer]
        features[i, 0] = bool(stems(sentence) & query)
        features[i, 1] = bool(matching)
        features[i, 2] = any(word.endswith(("에게", "한테")) for word in matching)
        features[i, 3] = any(word.endswith(("는", "은", "가", "이")) for word in matching)
        for char in set(sentence):
            if char in alphabet:
                features[i, 4 + alphabet[char]] = 1
    return features


class StoryMemory(nn.Module):
    """Keep a separate recurrent state for each candidate. Never read a paired story."""

    def __init__(self, symbols, width=32):
        super().__init__()
        self.alphabet = {symbol: i for i, symbol in enumerate(symbols)}
        self.update = nn.GRUCell(4 + len(self.alphabet), width)
        self.read = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.read.weight)

    def prepare(self, questions):
        rows = []
        for prompt, choices in questions:
            if len(choices) != 2 or choices[0] == choices[1]:
                raise ValueError("Give two distinct candidate answers")
            first, second = map(stems, choices)
            # A noun shared by both answers cannot distinguish their colors.
            for answer in (first - second, second - first):
                rows.append(observations(prompt, answer, self.alphabet))
        if not rows:
            raise ValueError("Provide at least one question")
        device = self.read.weight.device
        return pad_sequence(rows, batch_first=True).to(device), torch.tensor(list(map(len, rows)), device=device)

    def forward(self, features, lengths, *, links=True):
        # If either candidate has no source in the story, keep the original scores.
        supported = features[:, :, 1].bool().any(1).view(-1, 2).all(1)
        if not links:
            features = features.clone()
            features[:, :, :4] = 0
        state = features.new_zeros(len(features), self.update.hidden_size)
        for i, sentence in enumerate(features.unbind(1)):
            state = torch.where((lengths > i)[:, None], self.update(sentence, state), state)
        scores = self.read(state).view(-1, 2)
        return (scores - scores.mean(1, keepdim=True)) * supported[:, None]
