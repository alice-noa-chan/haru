"""Build a separate set of Korean rule examples without altering the original archive."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from haru.data import LOCATIONS, NAMES, OBJECTS, particle
from haru.runtime import atomic_json


def corrections(split):
    """Map only complete noun and particle combinations used by the rule templates."""
    table = {}
    for noun in NAMES[split] + OBJECTS[split] + LOCATIONS[split]:
        for end, open_end in (("이", "가"), ("은", "는"), ("을", "를"), ("과", "와")):
            correct = particle(noun, end, open_end)
            table[noun + end] = table[noun + open_end] = correct
        # A final rieul takes 로, just like a vowel.
        direction = noun + ("로" if (ord(noun[-1]) - 0xAC00) % 28 in (0, 8) else "으로")
        table[noun + "로"] = table[noun + "으로"] = direction
    return table


def repair(row, split, table):
    prompt, answer = row["prompt"], row["answer"]
    if (
        row["source"] != "program_rules"
        or row["split"] != split
        or not prompt.strip()
        or not answer.strip()
        or row["text"] != prompt + answer
        or row["messages"] != [dict(role="user", content=prompt), dict(role="assistant", content=answer)]
    ):
        raise ValueError("Inconsistent Korean rule fields")
    fixed = re.sub(r"[가-힣]+", lambda match: table.get(match[0], match[0]), prompt)
    return dict(
        row,
        prompt=fixed,
        text=fixed + answer,
        messages=[dict(role="user", content=fixed), dict(role="assistant", content=answer)],
    )


def prompt_id(text):
    return hashlib.sha256("".join(unicodedata.normalize("NFC", text).split()).encode()).digest()


def build(source, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = {}
    report = {}
    with TemporaryDirectory(dir=output.parent) as folder:
        candidate = Path(folder) / "rules"
        candidate.mkdir()
        for split in ("val", "train"):
            table = corrections(split)
            filename = f"rules.{split}.jsonl"
            original = hashlib.sha256()
            written = hashlib.sha256()
            tasks = Counter()
            total = changed = duplicates = 0
            with (source / filename).open("rb") as reader, (candidate / filename).open("xb") as writer:
                for data in reader:
                    original.update(data)
                    total += 1
                    row = json.loads(data)
                    fixed = repair(row, split, table)
                    changed += fixed["prompt"] != row["prompt"]
                    key = prompt_id(fixed["prompt"])
                    if key in seen:
                        if seen[key] != fixed["answer"]:
                            raise ValueError(f"Conflicting answers in {filename} at line {total}")
                        duplicates += 1
                        continue
                    seen[key] = fixed["answer"]
                    tasks[fixed["task"]] += 1
                    encoded = (json.dumps(fixed, ensure_ascii=False) + "\n").encode()
                    writer.write(encoded)
                    written.update(encoded)
            if not tasks:
                raise ValueError(f"No unique records in {filename}")
            report[split] = dict(
                source_sha256=original.hexdigest(),
                sha256=written.hexdigest(),
                input=total,
                changed_prompts=changed,
                duplicates=duplicates,
                kept=sum(tasks.values()),
                tasks=dict(tasks),
            )
        atomic_json(candidate / "report.json", report)
        candidate.rename(output)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("packed/haru-v3"))
    p.add_argument("--output", type=Path, required=True)
    print(build(**vars(p.parse_args())))
