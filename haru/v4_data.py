"""Build a small English pilot corpus without mixing documents in a training window."""

import argparse
import hashlib
import json
from itertools import islice, zip_longest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


def documents(path):
    if path.suffix == ".parquet":
        from pyarrow.parquet import ParquetFile

        source = ParquetFile(path)
        columns = ["text", "split"] if "split" in source.schema_arrow.names else ["text"]
        for batch in source.iter_batches(batch_size=512, columns=columns):
            if len(columns) == 1:
                yield from batch.column(0).to_pylist()
            else:
                for row in batch.to_pylist():
                    if row["split"] != "eval_only":
                        yield row["text"]
    else:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("lang") == "en" and row.get("split") != "eval_only":
                    yield row["text"]


def split_documents(sources, limit):
    seen = set()
    train, valid = [], []
    streams = [islice(source, limit) for source in sources]
    for group in zip_longest(*streams):
        for text in group:
            if not text or not text.strip():
                continue
            key = hashlib.sha256(" ".join(text.lower().split()).encode()).digest()
            if key in seen:
                continue
            seen.add(key)
            (valid if key[0] < 10 else train).append(text.strip())
    return train, valid


def fit(texts, vocab):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)]
    )
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<pad>", "<eos>"],
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    if tok.get_vocab_size() != vocab:
        raise ValueError("Too little training text for the requested vocabulary")
    return tok


def padded_rows(tokens, length, eos, pad, *, balance_tails=False):
    """Predict every transition in one document once, including the final EOS."""
    if length < 1 or pad == eos or pad in tokens or eos in tokens:
        raise ValueError("Use a positive length and reserve the pad and EOS tokens")
    ids = [*tokens, eos]
    start = 0
    while start < len(tokens):
        remaining = len(tokens) - start
        size = min(remaining, length)
        # A 129-token document can use 65 and 64 targets instead of 128 and one.
        if balance_tails and length < remaining < 2 * length:
            size = (remaining + 1) // 2
        row = ids[start : start + size + 1]
        yield row + [pad] * (length + 1 - len(row))
        start += size


def windows(tok, texts, length, *, keep_endings=False):
    eos = tok.token_to_id("<eos>")
    for i in range(0, len(texts), 256):
        for encoded in tok.encode_batch(texts[i : i + 256]):
            if keep_endings:
                yield from padded_rows(encoded.ids, length, eos, tok.token_to_id("<pad>"), balance_tails=True)
                continue
            ids = encoded.ids + [eos]
            for start in range(0, len(ids) - length, length):
                yield ids[start : start + length + 1]


def prepare(paths, output, limit, length, vocab):
    if not 258 <= vocab <= 65536 or min(length, limit) < 1:
        raise ValueError("Invalid vocabulary, length or document limit")
    train, valid = split_documents([documents(p) for p in paths], limit)
    if not valid or not train:
        raise ValueError("Increase the document limit to populate both splits")
    tok = fit(train, vocab)
    output.mkdir(parents=True, exist_ok=False)
    tok.save(str(output / "tokenizer.json"))
    meta = {"sources": [p.name for p in paths], "length": length, "vocab": vocab, "limit_per_source": limit}
    for name, texts in (("train", train), ("valid", valid)):
        path = output / f"{name}.bin"
        with path.open("wb") as f:
            for row in windows(tok, texts, length):
                f.write(np.asarray(row, dtype="<u2").tobytes())
        count = path.stat().st_size // (2 * (length + 1))
        if not count:
            raise ValueError(f"No full windows in {name}. Use more data or shorter windows.")
        meta[name] = {"documents": len(texts), "windows": count, "tokens": count * length}
    (output / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=8000)
    p.add_argument("--length", type=int, default=256)
    p.add_argument("--vocab", type=int, default=8192)
    args = p.parse_args()
    print(prepare(args.inputs, args.output, args.limit, args.length, args.vocab))
