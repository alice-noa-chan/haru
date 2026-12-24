"""Compare the two-pass peer and dense greedy continuations on identical inputs."""

import numpy as np
import torch
from tokenizers import Tokenizer

from haru.context_generation import continuations, summarize
from haru.peer_fit import parser
from haru.peer_measure import load_models
from haru.profiles import load_profile
from haru.reasoning_io import load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows


def compare(model, prompts, pad, eos):
    dense = continuations(model, prompts, "none", pad, eos, 16)
    peer = continuations(model, prompts, "medium", pad, eos, 16)
    return dict(dense=summarize(dense, dense), medium=summarize(peer, dense))


def run(args):
    path = args.output / "generation.json"
    if path.exists():
        raise FileExistsError(path)
    model, _, identity, report = load_models(args)
    meta = load_sample(load_profile("sora"), args.data, identity)
    valid = read_rows(args.data, meta, "valid")
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    pad, eos = tok.token_to_id("<pad>"), tok.token_to_id("<eos>")
    order = np.random.default_rng(671).permutation(len(valid))[4608:]
    candidates = valid[order, :48]
    prompts = torch.tensor(candidates[~np.isin(candidates, [pad, eos]).any(1)][:16], dtype=torch.long)
    if prompts.shape != (16, 48):
        raise ValueError("Need 16 complete English prompts")
    report["results"] = compare(model, prompts, pad, eos)
    atomic_json(path, report)
    print({k: (v["changed"], v["repeated"], v["total"]) for k, v in report["results"].items()})


if __name__ == "__main__":
    run(parser().parse_args())
