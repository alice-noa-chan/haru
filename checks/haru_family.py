"""Measure base Haru checkpoints on identical Korean test text and paired questions."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from checks.release_validation import load_run, sha256
from checks.story_quality import cases, summarize
from data_utils import normalize_text
from haru.runtime import atomic_json
from tokenizer_utils import StoryTokenizer

LEGACY = {
    "v1": "runs/haru/transformers",
    "v1_1": "runs/haru-v2-binding/transformers/transformers",
    "v2": "runs/haru-v2-unfolded/transformers",
    "v3_student": "runs/haru-v3-students/final-releases/gated8-13m",
    "v3_pairshare": "runs/haru-v3-students/final-releases/pairshare8-r48",
    "v3_teacher": "runs/haru-v3/releases/teacher-base",
}
CURRENT = {
    "haru": "runs/haru-v4-screened",
    "haru_large": "runs/haru-screened",
    "haru_student": "runs/haru-v4-screened",
    "haru_large_epoch3": "runs/haru-screened",
}
NAMES = [*LEGACY, *CURRENT]
COUNTS = {"story": 512, "textbooks": 128}
DATA = Path("packed/haru-v3")
OUT = Path("runs/family-comparison")


class Codec:
    def __init__(self, name):
        self.legacy = name in LEGACY
        if self.legacy:
            self.path = Path(LEGACY[name]) / "tokenizer.model"
            self.tok = StoryTokenizer(self.path)
        else:
            self.path = Path(CURRENT[name]) / "tokenizer.json"
            self.tok = Tokenizer.from_file(str(self.path))

    def encode(self, text):
        if self.legacy:
            return self.tok.encode(text, add_bos=True)
        return self.tok.encode(text).ids

    def split(self, prompt, full):
        prefix = self.encode(prompt)
        ids = self.encode(full)
        if not prefix or len(ids) <= len(prefix) or ids[: len(prefix)] != prefix or len(ids) > 512:
            raise ValueError("Missing continuation or inconsistent token boundary")
        content = ids[1:] if self.legacy else ids
        if self.tok.decode(content) != full:
            raise ValueError("The tokenizer cannot reproduce the text")
        return ids, len(prefix)


def panel(domain):
    with (DATA / f"{domain}.test.jsonl").open(encoding="utf-8") as stream:
        texts = [json.loads(line)["text"] for line in stream]
    random.Random(1337).shuffle(texts)
    codecs = [Codec(name) for name in LEGACY]
    codecs.extend(Codec(name) for name in {v: k for k, v in CURRENT.items()}.values())
    result = []
    seen = set()
    for text in texts:
        text = " ".join(normalize_text(text).split())[:240].rstrip()
        prefix, space, rest = text.partition(" ")
        if not space or len(rest) < 32 or text in seen:
            continue
        try:
            for codec in codecs:
                codec.split(prefix, text)
        except ValueError:
            continue
        result.append(text)
        seen.add(text)
        if len(result) == COUNTS[domain]:
            return result
    raise ValueError("Not enough shared test passages")


def load(name):
    if name in CURRENT:
        model, _, _, _, folder = load_run(name)
        return model, folder / "best.pt"
    from modeling_cfrd import CFRDForCausalLM
    from modeling_haru_dense import HaruDenseForCausalLM

    cls = HaruDenseForCausalLM if name.startswith("v3") else CFRDForCausalLM
    model, info = cls.from_pretrained(LEGACY[name], output_loading_info=True, local_files_only=True)
    if any(info.values()):
        raise ValueError(f"Legacy weights changed: {info}")
    return model.float().eval(), Path(LEGACY[name]) / "model.safetensors"


def continuation_batches(requests, batch_size):
    order = sorted(range(len(requests)), key=lambda i: len(requests[i][0]))
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        group = [requests[i] for i in indices]
        width = max(len(ids) for ids, _ in group)
        ids = torch.tensor([ids + [0] * (width - len(ids)) for ids, _ in group])
        positions = torch.arange(1, width)
        keep = (positions >= torch.tensor([offset for _, offset in group])[:, None]) & (
            positions < torch.tensor([len(seq) for seq, _ in group])[:, None]
        )
        yield indices, ids, keep


@torch.inference_mode()
def losses(forward, requests, batch_size=8):
    """Return one total loss per continuation, without prefix, EOS or padding."""
    values = np.zeros(len(requests))
    for indices, ids, keep in continuation_batches(requests, batch_size):
        logits = forward(ids[:, :-1])
        loss = F.cross_entropy(logits[keep].float(), ids[:, 1:][keep], reduction="none")
        totals = torch.zeros_like(keep, dtype=torch.float32)
        totals[keep] = loss
        values[indices] = totals.sum(1, dtype=torch.float64).numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid test loss")
    return values


def evaluate(name, panels):
    model, weights = load(name)
    return evaluate_loaded(name, panels, model, weights)


def evaluate_loaded(name, panels, model, weights):
    codec = Codec(name)

    def predict(ids):
        return model(ids, use_cache=False).logits if codec.legacy else model(ids)

    result = dict(
        name=name,
        parameters=sum(p.numel() for p in model.parameters()),
        weights_sha256=sha256(weights),
        tokenizer_sha256=sha256(codec.path),
    )
    questions = [codec.split(p, p + " " + c) for *_, prompts, choices in cases() for p in prompts for c in choices]
    means = -losses(predict, questions) / [len(ids) - start for ids, start in questions]
    result["questions"] = summarize(torch.tensor(means).reshape(-1, 2, 2))
    for domain, texts in panels.items():
        prefix = [s.partition(" ")[0] for s in texts]
        requests = [codec.split(p, s) for p, s in zip(prefix, texts, strict=True)]
        bits = losses(predict, requests) / math.log(2)
        counts = [len(s) - len(p) for p, s in zip(prefix, texts, strict=True)]
        result[domain] = dict(
            digest=hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest(),
            bpc=float(bits.sum() / sum(counts)),
            bits=bits.tolist(),
            characters=counts,
        )
    return result


def paired(a, b):
    if a["digest"] != b["digest"] or a["characters"] != b["characters"]:
        raise ValueError("Mismatched passages")
    delta = np.array(a["bits"]) - np.array(b["bits"])
    size = np.array(a["characters"])
    sample = np.random.default_rng(1337).integers(0, len(size), size=(4000, len(size)))
    estimates = delta[sample].sum(1) / size[sample].sum(1)
    return dict(
        delta_bpc=float(delta.sum() / size.sum()),
        interval_95=np.quantile(estimates, [0.025, 0.975]).tolist(),
        lower_loss=int((delta < 0).sum()),
    )


def report(names):
    results = {name: json.loads((OUT / f"{name}.json").read_bytes()) for name in names}
    summary = {}
    for name, record in results.items():
        if record["name"] != name:
            raise ValueError("Wrong comparison file")
        row = {key: value for key, value in record.items() if key not in COUNTS}
        for domain, count in COUNTS.items():
            entry = record[domain]
            if len(entry["bits"]) != count or len(entry["characters"]) != count:
                raise ValueError("Missing passages")
            row[domain] = dict(
                bpc=entry["bpc"], documents=count, characters=sum(entry["characters"]), digest=entry["digest"]
            )
            if name != "haru":
                row[domain]["haru_minus_this_model"] = paired(results["haru"][domain], entry)
        summary[name] = row
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+", choices=NAMES)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        atomic_json(args.report, report(args.names))
    else:
        torch.set_num_threads(4)
        OUT.mkdir(exist_ok=True, parents=True)
        panels = {domain: panel(domain) for domain in COUNTS}
        for name in args.names:
            result = evaluate(name, panels)
            atomic_json(OUT / f"{name}.json", result)
            print(name, result["parameters"], result["questions"], {k: result[k]["bpc"] for k in COUNTS}, flush=True)
