"""Look for complete evaluation prompts in Korean story documents, including across row boundaries."""

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from checks.goal_order import pairs as order_pairs
from checks.pilot_data import check
from checks.purpose_cases import held_out
from checks.story_events import challenge, longer_chains
from checks.story_memory import examples
from checks.story_quality import cases
from checks.writing_data import scenes
from checks.writing_transfer import open_requests, probes
from haru.profiles import STORY_PROFILES, load_profile
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


def normalized(text):
    return "".join(unicodedata.normalize("NFC", text).split())


def evaluation_prompts():
    for _, pair in order_pairs():
        for case in pair:
            yield case.request.prompt
    for request in open_requests():
        yield request.prompt
    for _, pair in held_out():
        for case in pair:
            yield case.request.prompt
    for _, _, _, pair, _ in cases():
        yield from pair
    for group in (examples(True), challenge(), longer_chains()):
        for _, pair, _ in group:
            yield from pair
    for split in ("familiar", "combination", "paraphrase"):
        for scene in scenes(split):
            yield scene.request.prompt
    for _, request, _, _ in probes():
        yield request.prompt


def documents(rows, tokenizer):
    """Read validated padded rows. Only the first row contributes its initial token."""
    end = tokenizer.token_to_id("<eos>")
    tokens = []
    for row in rows:
        real = row[: int((row != 0).sum())].tolist()
        if tokens and tokens[-1] != real[0]:
            raise ValueError("Broken story boundary")
        tokens.extend(real[1:] if tokens else real)
        if tokens[-1] == end:
            yield tokenizer.decode(tokens[:-1])
            tokens.clear()
    if tokens:
        raise ValueError("The last story has no EOS")


class PromptIndex:
    """Skip impossible starts in native code and keep overlapping matches."""

    def __init__(self, prompts):
        self.lookup = defaultdict(list)
        for prompt in prompts:
            if not prompt:
                raise ValueError("Empty evaluation prompt")
            self.lookup[prompt[:8]].append(prompt)
        self.lengths = {len(prefix) for prefix in self.lookup}
        starts = "".join(sorted({prefix[0] for prefix in self.lookup}))
        self.pattern = re.compile("[" + re.escape(starts) + "]") if starts else None

    def matches(self, doc):
        """Accept a document normalized in the same way as the indexed prompts."""
        found = set()
        if self.pattern is None:
            return found
        for match in self.pattern.finditer(doc):
            i = match.start()
            for n in self.lengths:
                for prompt in self.lookup.get(doc[i : i + n], ()):
                    if doc.startswith(prompt, i):
                        found.add(prompt)
        return found


def scan(texts, prompts):
    index = PromptIndex(prompts)
    hits = Counter()
    count = affected = 0
    for text in texts:
        found = index.matches(normalized(text))
        count += 1
        affected += bool(found)
        hits.update(found)
    return dict(documents=count, affected_documents=affected, matched_prompts=len(hits))


def audit(profile, root):
    report = check(profile, root)
    meta = json.loads((root / "manifest.json").read_bytes())
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    prompts = {normalized(p) for p in evaluation_prompts()}
    summary = dict(profile=profile.key, hashes=report["hashes"], prompts=len(prompts))
    for split in ("train", "valid"):
        rows = read_rows(root, meta, split)
        summary[split] = scan(documents(rows, tok), prompts)
        if summary[split]["documents"] != meta[split]["documents"]:
            raise ValueError("Unexpected number of decoded stories")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=STORY_PROFILES, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    result = audit(load_profile(args.profile), args.data)
    atomic_json(args.output, result)
    print(result)
    if any(result[k]["matched_prompts"] for k in ("train", "valid")):
        raise SystemExit("Found evaluation prompts in the sample. Inspect the split before using its scores.")
