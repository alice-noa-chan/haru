"""Measure repetition after candidate edits on the same prompts as the peer trial."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from haru.architecture.candidates import CandidateDecoder
from haru.candidate_public import load_heads
from haru.context_generation import continuations, summarize
from haru.mix_trial import checksum
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


def compare(base, heads, prompts, pad, eos, steps=16):
    def generate(model):
        return continuations(model, prompts, None, pad, eos, steps)

    reference = generate(base)
    results = {"dense": summarize(reference, reference)}
    for name in ("draft", "combined"):
        model = CandidateDecoder(base, heads[name]).eval()
        results[name + "_guard"] = summarize(generate(model), reference)
        if name == "combined":
            results[name] = summarize(generate(partial(model, guard=False)), reference)
    return results


def prompt_rows(valid, pad, eos):
    order = np.random.default_rng(671).permutation(len(valid))[4608:]
    candidates = valid[order, :48]
    selected = order[~np.isin(candidates, [pad, eos]).any(1)][:16]
    prompts = torch.tensor(valid[selected, :48], dtype=torch.long)
    if prompts.shape != (16, 48):
        raise ValueError("Need 16 complete English prompts")
    return prompts, checksum(selected)


def run(args):
    output = args.output / "generation.json"
    if output.exists():
        raise FileExistsError(output)
    profile = load_profile("sora")
    tokfile = args.data / "tokenizer.json"
    base, identity, binding = load_base(profile, args.base, tokfile)
    base.eval()
    heads = load_heads(args.output, binding)
    tok = Tokenizer.from_file(str(tokfile))
    pad, eos = tok.token_to_id("<pad>"), tok.token_to_id("<eos>")
    valid = read_rows(args.data, load_sample(profile, args.data, identity), "valid")
    prompts, prompt_hash = prompt_rows(valid, pad, eos)
    results = compare(base, heads, prompts, pad, eos)
    report = dict(binding=binding, training=digest(args.output / "english.json"), prompts=prompt_hash, results=results)
    atomic_json(output, report)
    print({k: (v["changed"], v["repeated"], v["total"]) for k, v in results.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
