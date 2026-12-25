"""Screen the exact story files and keep private exclusion indices outside git."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from haru.runtime import atomic_json

CONTACT = re.compile(r"@|https?://|www\.|(?:\d[\s().+-]*){7}|주소지|주민등록|계좌번호|전화번호", re.I)
REVIEW = re.compile(r"자살|자해|강간|성폭|음란|포르노|성기 노출|살해|시체|참수|고문을|마약|도박|욕설|씨발")
HANGUL = re.compile("[가-힣]")
LATIN = re.compile("[a-zA-Z]")


def reasons(text, prompts):
    if CONTACT.search(text):
        yield "contact_or_identifier"
    if REVIEW.search(text):
        yield "sensitive_term"
    if not HANGUL.search(text) or (LATIN.search(text) and len(LATIN.findall(text)) > len(HANGUL.findall(text))):
        yield "language"
    if any(p in text for p in prompts):
        yield "writing_prompt"


def scan(path, expected, prompts):
    checksum = hashlib.sha256()
    flags = Counter()
    excluded = []
    count = 0
    with path.open("rb") as stream:
        for index, line in enumerate(stream):
            checksum.update(line)
            count += 1
            found = list(reasons(json.loads(line)["text"], prompts))
            if found:
                flags.update(found)
                excluded.append(index)
    if checksum.hexdigest() != expected["sha256"] or count != expected["documents"]:
        raise ValueError("The source differs from the audited input")
    return dict(documents=count, sha256=checksum.hexdigest(), flags=dict(flags), excluded=excluded)


def main():
    from checks.scale_data import PROMPTS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    source = json.loads(Path("runs/haru-100m-stories/manifest.json").read_bytes())["source"]
    if not source["clean"]:
        raise ValueError("Run the overlap audit first")
    results = {}
    for split in ("val", "train"):
        result = scan(Path(f"packed/haru-v3/story.{split}.jsonl"), source[split], PROMPTS)
        results[split] = result
        print(split, result["flags"], len(result["excluded"]), flush=True)
    atomic_json(args.output, results)


if __name__ == "__main__":
    main()
