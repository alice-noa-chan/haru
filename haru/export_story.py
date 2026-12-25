"""Build a checked Hugging Face folder locally for one completed Haru v4 run."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import ModelCard

from checks.release_validation import load_run, sha256
from checks.story_quality import summarize
from haru.runtime import atomic_json
from haru.story_continuation import continuation_order
from haru.story_hub import verify_files, write_files
from haru.v4_pilot import read_rows

FOLDERS = {
    "haru": "haru_4",
    "haru_large": "haru_4_large",
    "haru_student": "haru_4_student",
    "haru_large_epoch3": "haru_4_large_epoch3",
}
FILES = {
    "config.json",
    "configuration_haru_v4.py",
    "generation_config.json",
    "LICENSE-CODE",
    "model.safetensors",
    "modeling_haru_v4.py",
    "tokenizer.json",
    "tokenizer_config.json",
    "README.md",
    "evaluation.json",
    "requirements.txt",
}


def selected_targets(data, meta, report):
    steps = report["monitor"]["best_update"]
    if not 0 < steps <= report["updates"]:
        raise ValueError("Invalid selected update")
    rows = read_rows(data, meta, "train")
    if "continuation" in report:
        order = continuation_order(len(rows), report["batch"], report["seed"])
        if (
            len(order) != report["updates"] * report["batch"]
            or hashlib.sha256(order.astype("<i8").tobytes()).hexdigest() != report["order_sha256"]
        ):
            raise ValueError("Continuation order changed")
    else:
        order = np.random.default_rng(report["seed"]).permutation(len(rows))
    selected_rows = order[: steps * report["batch"]]
    # Scan the mapped corpus in file order. Only the small count array needs random access.
    counts = np.empty(len(rows), dtype=np.int32)
    for i in range(0, len(rows), 4096):
        counts[i : i + 4096] = np.count_nonzero(rows[i : i + 4096, 1:], axis=1)
    return int(counts[selected_rows].sum(dtype=np.int64))


def validation_metrics(folder, report):
    metrics = json.loads((folder / "validation.json").read_bytes())
    step = report["monitor"]["best_update"]
    if (
        metrics["checkpoint_sha256"] != sha256(folder / "best.pt")
        or metrics["selected_update"] != step
        or metrics["profile"] != report["product"]["profile"]
        or metrics["selection"]["rows"] != 1024
        or metrics["reserved"]["rows"] != 9078
        or not math.isclose(metrics["selection"]["nll"], report["monitor"]["best_nll"], abs_tol=0.002, rel_tol=0.002)
    ):
        raise ValueError("Wrong validation report for the selected weights")
    path = folder / f"questions-{step}.json"
    if not path.exists() and "continuation" in report:
        path = folder / "questions.json"
    entry = json.loads(path.read_bytes())[str(step)]
    if entry["vocab"] != report["sample_sha256"]["tokenizer.json"] or len(entry["means"]) != 192:
        raise ValueError("Question report does not use the selected vocabulary or all pairs")
    metrics["fact_reversals"] = summarize(torch.tensor(entry["means"], dtype=torch.float64).reshape(-1, 2, 2))
    return metrics


def matched_metric(path, metrics):
    result = json.loads(path.read_bytes())
    score = result[metrics["profile"]]
    if (
        score["checkpoint_sha256"] != metrics["checkpoint_sha256"]
        or result["stories"] != metrics["reserved"]["rows"]
        or result["continuation_bytes"] <= 0
        or not math.isfinite(score["bits_per_byte"])
        or score["bits_per_byte"] <= 0
    ):
        raise ValueError("The story comparison does not match the selected checkpoint")
    return dict(stories=result["stories"], continuation_bytes=result["continuation_bytes"], **score)


def card(name, source, report, metrics):
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_.-]+", source):
        raise ValueError("Use a dataset ID in owner/name form")
    c = report["config"]
    evaluation = metrics["reserved"]
    title = "Haru v4" if name == "haru" else "Haru Large v4"
    training = ""
    if name == "haru_large_epoch3":
        title = "Haru Large v4 (continued)"
        training = f"""

The parent completed one pass over the same Korean stories. We added a
rank-six channel gate to the last attention layer, restarted the optimizers
and trained all weights for two further passes. The table counts updates
and targets since the restart. The selected checkpoint includes
{metrics["cumulative_targets"]:,} prediction targets across both runs,
including repeated stories. Selection can precede the end of epoch three.
"""
    if name == "haru_student":
        title = "Haru Student v4"
        kd = report["distillation"]
        training = f"""
This student was initialized from scratch. Its frozen teacher was Haru
Large v4 at update {kd["teacher_update"]:,}. At shared token boundaries,
the teacher contributed {kd["weight"]:.0%} of the loss through KL divergence
at temperature {kd["temperature"]:g}. Each teacher token contributed its
probability to the first token in its student expansion. Other positions
used the original labels alone. Inference needs only this folder.
"""
    comparison = ""
    if "continuations" in metrics:
        score = metrics["continuations"]
        comparison = f"""
We also gave each Haru model the text before the first space in those
same stories. This model scored **{score["bits_per_byte"]:.5f} bits per
UTF-8 byte** on the remaining {score["continuation_bytes"]:,} bytes,
including the first space and excluding EOS and padding. Lower is better.
"""
    return f"""---
language:
- ko
library_name: transformers
pipeline_tag: text-generation
datasets:
- {source}
tags:
- custom_code
- causal-lm
- story-generation
---

# {title}

This Korean base model continues short stories. Give it the beginning of
a scene in Korean. It was trained to predict the next token and has no
chat or instruction tuning.

## Run locally

Install the packages in `requirements.txt`. Review the included Python
files before enabling custom code. Run this example from this folder.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

path = "."
model = AutoModelForCausalLM.from_pretrained(
    path, trust_remote_code=True, local_files_only=True
).eval()
tok = AutoTokenizer.from_pretrained(path, config=model.config, local_files_only=True)
inputs = tok("어느 날, 작은 토끼가 숲속에서 반짝이는 열쇠를 발견했어요.", return_tensors="pt")
ids = model.generate(**inputs, max_new_tokens=64, do_sample=True, temperature=0.8, top_p=0.92)
print(tok.decode(ids[0], skip_special_tokens=True))
```

## Model and training

| Property | Value |
| --- | ---: |
| Trainable parameters | {report["parameters"]:,} |
| Decoder layers | {c["layers"]} |
| Hidden width | {c["width"]} |
| Query heads / key-value heads | {c["heads"]} / {c["kv_heads"]} |
| Feed-forward width | {c["ffn"]:,} |
| Vocabulary | {c["vocab"]:,} |
| Configured context | {c["context"]:,} |
| Maximum training window | 256 targets |
| Selected update / total | {metrics["selected_update"]:,} / {report["updates"]:,} |
| Prediction targets through selected update | {metrics["selected_targets"]:,} |
| Training batch | {report["batch"]} windows |

The dense decoder uses partial rotary positions, query and key
normalization, attention head gates, SwiGLU and tied embeddings.
Weights are stored as float32 safetensors. The training run used BF16,
Muon and AdamW, with {report["warmup"]:,} warmup updates followed by cosine decay.
Use this model's own tokenizer. Padding is ID 0 and EOS is ID 1.
Longer contexts than those used in training remain untested.{training}

## Data and evaluation

Training used a screened Korean story split derived from
[{source}](https://huggingface.co/datasets/{source}), distributed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The preparation
removed duplicates and flagged records, separated validation stories and
encoded each document in independent windows. No corpus files are included.

The selected checkpoint minimized loss on 1,024 validation stories.
On another {evaluation["rows"]:,} validation stories withheld from checkpoint
selection, the mean negative log likelihood was **{evaluation["nll"]:.4f}**
nats per non-padding target and perplexity was **{evaluation["perplexity"]:.2f}**.
Per-token scores depend on the vocabulary. They do not directly compare
models with different tokenizers.
{comparison}
In an internal diagnostic the model answered both variants of
**{metrics["fact_reversals"]["strict"]} out of 48** paired questions correctly.
Each pair changes one story fact. The model picked the same answer in
{metrics["fact_reversals"]["unchanged"]} pairs. Scoring ranks the two candidate answers by
mean log probability per answer token. These development checks do not
establish general reasoning, creativity or public benchmark performance.

## Limitations and terms

The model can repeat text, invent details, contradict earlier facts and
produce inappropriate material. Review outputs before sharing them with
children. The data screen cannot guarantee safety or privacy.

The included implementation is covered by LICENSE-CODE. The dataset
license above applies to the source data. A separate license for the
model weights has not been specified.
"""


def check_contents(path):
    names = {p.name for p in path.iterdir()}
    if (
        names - FILES - {"special_tokens_map.json"}
        or FILES - names
        or any(not p.is_file() or p.is_symlink() for p in path.iterdir())
    ):
        raise ValueError("Missing or unexpected file in the model folder")
    ModelCard.load(str(path / "README.md"))
    return {key: sha256(path / key) for key in sorted(names)}


def export(name, source, destination, comparison=None):
    target = destination / FOLDERS[name]
    if target.exists():
        raise FileExistsError(target)
    model, meta, report, data, folder = load_run(name)
    if name == "haru_large_epoch3" and report["monitor"]["best_update"] == 0:
        raise ValueError("The parent won selection. Keep the original Large export.")
    metrics = validation_metrics(folder, report)
    if name == "haru_student":
        metrics["distillation"] = report["distillation"]
        if comparison is not None:
            raise ValueError("The two-model comparison contains no student scores")
    if comparison is not None:
        metrics["continuations"] = matched_metric(comparison, metrics)
    metrics["selected_targets"] = selected_targets(data, meta, report)
    if metrics["selected_update"] == report["updates"] and metrics["selected_targets"] != report["tokens"]:
        raise ValueError("Final target count changed")
    if name == "haru_large_epoch3":
        from checks.continue_large import WEIGHTS

        origin = report["continuation"]
        parent = json.loads((WEIGHTS.parent / "report.json").read_bytes())
        if (
            sha256(WEIGHTS) != origin["parent_sha256"]
            or parent["monitor"]["best_update"] != origin["previous_updates"]
            or parent["tokens"] != selected_targets(data, meta, parent)
        ):
            raise ValueError("The parent checkpoint or target count changed")
        metrics["continuation"] = origin
        metrics["cumulative_targets"] = parent["tokens"] + metrics["selected_targets"]
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as stage:
        bundle = Path(stage) / FOLDERS[name]
        tokenizer = data / "tokenizer.json"
        write_files(model, tokenizer, bundle)
        metrics["export_checks"] = verify_files(model, tokenizer, bundle)
        atomic_json(bundle / "evaluation.json", metrics)
        (bundle / "README.md").write_text(card(name, source, report, metrics), encoding="utf-8")
        (bundle / "requirements.txt").write_text(
            "torch==2.12.1\ntransformers==5.12.1\nsafetensors==0.8.0\ntokenizers==0.22.2\n", encoding="utf-8"
        )
        sums = check_contents(bundle)
        if sums["tokenizer.json"] != report["sample_sha256"]["tokenizer.json"]:
            raise ValueError("Tokenizer bytes changed")
        bundle.rename(target)
    atomic_json(destination / (FOLDERS[name] + "-sha256.json"), sums)
    print(target, report["parameters"], metrics["selected_update"], metrics["export_checks"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", choices=FOLDERS)
    p.add_argument("--dataset", required=True)
    p.add_argument("--comparison", type=Path, help="Optional output from checks.story_bytes")
    p.add_argument("--destination", type=Path, default=Path("runs/huggingface"))
    args = p.parse_args()
    export(args.profile, args.dataset, args.destination, args.comparison)
