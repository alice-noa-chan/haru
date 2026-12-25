"""Check the local Korean sources together before choosing a training mix."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from checks.story_overlap import PromptIndex, evaluation_prompts, normalized
from haru.runtime import atomic_json

SOURCES = ("story", "textbooks", "wiki", "web", "rules")
BUCKETS = 32


def inspect_file(path, folder, source, split, prompts):
    expected = "program_rules" if source == "rules" else source
    checksum = hashlib.sha256()
    index = PromptIndex(prompts)
    found = set()
    counts = dict(documents=0, empty=0, reserved=0, affected_documents=0, characters=0, utf8_bytes=0)
    directory = folder / split / source
    directory.mkdir(parents=True)
    with ExitStack() as stack:
        files = [stack.enter_context((directory / str(i)).open("wb")) for i in range(BUCKETS)]
        with path.open("rb") as stream:
            for line, data in enumerate(stream, 1):
                checksum.update(data)
                row = json.loads(data)
                text = row.get("text")
                if row.get("source") != expected or row.get("split") != split or not isinstance(text, str):
                    raise ValueError(f"Unexpected source, split or text in {path.name} at line {line}")
                key = normalized(text)
                matches = index.matches(key)
                found.update(matches)
                counts["documents"] += 1
                counts["empty"] += not key
                counts["reserved"] += "<pad>" in text or "<eos>" in text
                counts["affected_documents"] += bool(matches)
                counts["characters"] += len(text)
                counts["utf8_bytes"] += len(text.encode())
                digest = hashlib.sha256(key.encode()).digest()
                files[digest[0] % BUCKETS].write(digest)
    if not counts["documents"]:
        raise ValueError(f"Empty source file: {path.name}")
    return dict(**counts, sha256=checksum.hexdigest(), matched_prompts=len(found))


def compare(folder, names):
    """Index one hash partition at a time, always visiting validation first."""
    repeats = {name: Counter() for name in names}
    for bucket in range(BUCKETS):
        first = {}
        for split, source in names:
            data = (folder / split / source / str(bucket)).read_bytes()
            if len(data) % 32:
                raise ValueError("Incomplete document fingerprint")
            for offset in range(0, len(data), 32):
                digest = data[offset : offset + 32]
                if digest in first:
                    repeats[split, source][first[digest]] += 1
                else:
                    first[digest] = f"{split}/{source}"
    return repeats


def audit(source, prompts, sources=SOURCES, workers=1, rules=None):
    if not sources or len(set(sources)) != len(sources) or not set(sources) <= set(SOURCES) or workers < 1:
        raise ValueError("Use distinct Korean sources and at least one worker")
    prompts = sorted(set(prompts))
    names = [(split, name) for split in ("val", "train") for name in sources]
    report = dict(
        prompts=len(prompts),
        prompt_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        sources=list(sources),
        val={},
        train={},
    )
    with TemporaryDirectory() as temp, ExitStack() as stack:
        folder = Path(temp)
        pool = stack.enter_context(ProcessPoolExecutor(max_workers=workers)) if workers > 1 else None
        jobs = {}
        for split, name in names:
            root = rules if name == "rules" and rules is not None else source
            args = (root / f"{name}.{split}.jsonl", folder, name, split, prompts)
            jobs[split, name] = pool.submit(inspect_file, *args) if pool else inspect_file(*args)
        for (split, name), job in jobs.items():
            report[split][name] = job.result() if pool else job
        repeats = compare(folder, names)
    for split, name in names:
        stats = report[split][name]
        stats["copies_of"] = dict(repeats[split, name])
        stats["repeated_validation"] = sum(n for k, n in stats["copies_of"].items() if k.startswith("val/"))
        stats["duplicates"] = sum(stats["copies_of"].values())
    report["clean"] = not any(
        report[s][n][field] for s, n in names for field in ("duplicates", "empty", "reserved", "affected_documents")
    )
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("packed/haru-v3"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rules", type=Path, help="Read both rule files from a separate candidate folder")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh report path")
    result = audit(args.source, {normalized(t) for t in evaluation_prompts()}, workers=args.workers, rules=args.rules)
    atomic_json(args.output, result)
    for split in ("val", "train"):
        for source, info in result[split].items():
            print(split, source, info["documents"], info["copies_of"], info["affected_documents"], info["reserved"])
    if not result["clean"]:
        raise SystemExit("Inspect the reported records before mixing sources")
