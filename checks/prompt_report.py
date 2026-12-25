"""Join the fixed prompt runs and show original continuations beside their inputs."""

import argparse
import json
from pathlib import Path

from checks.prompt_compare import PROMPTS, probes, score_probes
from haru.architecture.reasoning import EFFORTS
from haru.runtime import atomic_json

LABELS = {
    "v2": "Haru v2",
    "v3_student": "v3 Student",
    "v3_teacher": "v3 Teacher",
    "haru": "Haru v4",
    "haru_student": "v4 Student",
    "haru_large": "v4 Large",
}
ALL_LABELS = {
    "v1": "Haru v1",
    "v1_1": "Haru v1.1",
    "v2": "Haru v2",
    "v3_student": "v3 Student",
    "v3_pairshare": "v3 PairShare",
    "v3_teacher": "v3 Teacher",
    "haru": "Haru v4",
    "haru_student": "v4 Student",
    "haru_large": "v4 Large (1 epoch)",
    "haru_large_epoch3": "v4 Large (3 epochs)",
}


def labels_for(models):
    for candidate in (LABELS, ALL_LABELS):
        if models.keys() == candidate.keys():
            return candidate
    raise ValueError("Expected the original six models or the complete ten-model panel")


def repeats(text):
    """Count occurrences beyond the first copy of each 10-character span."""
    sample = "".join(text.split())[:80]
    spans = [sample[i : i + 10] for i in range(len(sample) - 9)]
    return len(spans) - len(set(spans)), len(spans)


def metrics(entry, original):
    stories = entry["stories"]
    answers = entry["answers"]
    if len(stories) != len(PROMPTS) or score_probes(answers) != entry["recall"]:
        raise ValueError("Incomplete stories or incorrect mention count")
    dupes, spans = zip(*(repeats(row["text"]) for row in stories), strict=True)
    return dict(
        **entry["recall"],
        changed_stories=sum(a["text"] != b["text"] for a, b in zip(stories, original["stories"], strict=True)),
        changed_probes=sum(a["text"] != b["text"] for a, b in zip(answers, original["answers"], strict=True)),
        repeated_spans=sum(dupes),
        total_spans=sum(spans),
        reached_eos=sum(row["stop"] == "eos" for row in stories),
    )


def combine(paths):
    models = {}
    for path in paths:
        report = json.loads(path.read_bytes())
        if (
            report["prompts"] != PROMPTS
            or report["probes"] != [list(p) for p in probes()]
            or report["decoding"] != "greedy"
            or report["max_new_tokens"] != 48
            or models.keys() & report["models"].keys()
        ):
            raise ValueError("Expected unique models and matching fixed prompts and generation settings")
        models.update(report["models"])
    summary = {}
    for name in labels_for(models):
        record = models[name]
        outputs = record["outputs"]
        expected = set(EFFORTS) if name.startswith("haru") else {"none"}
        if set(outputs) != expected or any(entry["passes"] != EFFORTS[key] for key, entry in outputs.items()):
            raise ValueError("Incomplete effort sweep")
        summary[name] = {k: v for k, v in record.items() if k != "outputs"}
        summary[name]["metrics"] = {k: metrics(v, outputs["none"]) for k, v in outputs.items()}
    return models, summary


def markdown(models, summary):
    labels = labels_for(models)
    lines = [
        "# Korean story continuations",
        "",
        "Greedy generation on local base models. The text under each heading is the continuation alone.",
        "A limit stop means the last sentence may be incomplete. No output has been rewritten.",
        "",
        "| Model | Effort | Changed stories / 4 | Changed probes / 24 | Correct mentions / 24 | Both swaps / 12 | Repeated spans |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, label in labels.items():
        for effort, m in summary[name]["metrics"].items():
            lines.append(
                f"| {label} | {effort} | {m['changed_stories']} | {m['changed_probes']} | {m['correct']} | "
                f"{m['strict']} | {m['repeated_spans']} / {m['total_spans']} |"
            )
    lines.extend(
        [
            "",
            "Changes are relative to the same model with review off. Repeated spans count copies of 10 characters",
            "within the first 80 non-whitespace characters per story. This is a small descriptive check.",
        ]
    )
    for index, prompt in enumerate(PROMPTS):
        lines.extend(["", f"## Opening {index + 1}", "", "> " + prompt])
        for name, label in labels.items():
            groups = {}
            for effort, output in models[name]["outputs"].items():
                row = output["stories"][index]
                groups.setdefault((row["text"], row["tokens"], row["stop"]), []).append(effort)
            for (text, tokens, stop), efforts in groups.items():
                lines.extend(["", f"### {label} · {', '.join(efforts)} · {tokens} tokens · {stop}", "", "> " + text])
    lines.extend(
        [
            "",
            "## Object swaps",
            "",
            "The check searches the first 16 stripped characters of 12 generated tokens.",
            "The named object must appear and the other one must be absent. The full text is shown below.",
        ]
    )
    for index, (prompt, expected, other) in enumerate(probes()):
        lines.extend(["", f"### Probe {index + 1} · {expected} / {other}", "", "> " + prompt, ""])
        for name, label in labels.items():
            groups = {}
            for effort, output in models[name]["outputs"].items():
                groups.setdefault(output["answers"][index]["text"], []).append(effort)
            for text, efforts in groups.items():
                lines.append(f"- **{label} · {', '.join(efforts)}** {text}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    models, summary = combine(args.reports)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output / "metrics.json", summary)
    atomic_json(args.output / "outputs.json", dict(prompts=PROMPTS, probes=list(probes()), models=models))
    (args.output / "comparison.md").write_text(markdown(models, summary), encoding="utf-8")
