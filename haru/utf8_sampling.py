"""Keep incomplete UTF-8 characters across byte-level BPE tokens during sampling."""

import codecs

import torch


def byte_map():
    # ByteLevel leaves printable bytes in place and maps the rest above Latin-1.
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    table = {chr(b): b for b in direct}
    missing = [b for b in range(256) if b not in direct]
    table.update({chr(256 + i): b for i, b in enumerate(missing)})
    return table


# After the first continuation byte, only the number of bytes still needed
# matters. Four special lead bytes also restrict the next byte's range.
PREFIXES = (b"", b"\xc2", b"\xe1", b"\xf1", b"\xe0", b"\xed", b"\xf0", b"\xf4")
BYTES_NEEDED = (0, 1, 2, 3, 2, 2, 3, 3)


class ByteGuard:
    """Keep one UTF-8 state for each sequence while sampling or decoding greedily."""

    def __init__(self, transitions, count, device):
        self.transitions = transitions.to(device)
        self.byte_counts = torch.tensor(BYTES_NEEDED, device=device)
        self.states = torch.zeros(count, dtype=torch.long, device=device)

    def mask(self, logits, remaining, eos):
        next_states = self.transitions[self.states]
        needed = self.byte_counts[next_states.clamp_min(0)]
        logits.masked_fill_((next_states < 0) | (needed > remaining), -torch.inf)
        logits[self.states != 0, eos] = -torch.inf

    def advance(self, tokens):
        self.states = self.transitions[self.states, tokens]


def transition(prefix, piece):
    try:
        _, used = codecs.utf_8_decode(prefix + piece, "strict", False)
    except UnicodeDecodeError:
        return -1
    pending = (prefix + piece)[used:]
    if not pending:
        return 0
    # Python can defer a surrogate error until the third byte arrives.
    if len(pending) == 2 and pending[0] == 0xED and pending[1] >= 0xA0:
        return -1
    if pending in PREFIXES:
        return PREFIXES.index(pending)
    width = 2 if pending[0] < 0xE0 else 3 if pending[0] < 0xF0 else 4
    return width - len(pending)


def utf8_table(tokenizer):
    """Return the next state for every state and token. A negative state is forbidden."""
    table = byte_map()
    pieces = [tokenizer.id_to_token(i) for i in range(tokenizer.get_vocab_size())]
    try:
        raw = [bytes(table[c] for c in piece) for piece in pieces]
    except KeyError as error:
        raise ValueError("Use a ByteLevel tokenizer") from error
    if not {bytes([b]) for b in range(256)}.issubset(raw):
        raise ValueError("The tokenizer needs all 256 fallback bytes")
    return torch.tensor([[transition(prefix, piece) for piece in raw] for prefix in PREFIXES])
