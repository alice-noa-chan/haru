"""Generate or compare continuations with the matched wide and pair reviewers."""

from functools import partial

from tokenizers import Tokenizer

from haru.architecture.candidates import CandidateDecoder
from haru.architecture.duel import DuelDecoder
from haru.candidate_generation import prompt_rows
from haru.context_generation import continuations, summarize
from haru.duel_public import load_duels
from haru.inference import generate
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_base, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows
from haru.width_data import parser
from haru.width_public import load_heads

MODES = ("dense", "combined_16", "combined_32", "pair", "merged")


def select(base, heads, duel, mode):
    if mode == "dense":
        return base, {}
    if mode in ("combined_16", "combined_32"):
        count = 16 if mode == "combined_16" else 32
        return CandidateDecoder(base, heads[mode], count=count).eval(), {"guard": False}
    if mode not in ("pair", "merged") or duel is None:
        raise ValueError("Choose a fitted comparison")
    wide = heads["combined_32"] if mode == "merged" else None
    return DuelDecoder(base, duel, wide).eval(), {}


def compare(base, heads, duel, prompts, pad, eos):
    reference = continuations(base, prompts, None, pad, eos, 16)
    results = {"dense": summarize(reference, reference)}
    for mode in MODES[1:]:
        model, options = select(base, heads, duel, mode)
        rows = continuations(partial(model, **options), prompts, None, pad, eos, 16)
        results[mode] = summarize(rows, reference)
        print(mode, results[mode]["changed"], results[mode]["repeated"], flush=True)
    return results


def run(args):
    profile = load_profile("sora")
    tokfile = args.data / "tokenizer.json"
    base, identity, binding = load_base(profile, args.base, tokfile)
    base.eval()
    tok = Tokenizer.from_file(str(tokfile))
    heads = load_heads(args.output, binding) if args.compare or args.mode != "dense" else {}
    duel = load_duels(args.output, binding)["combined"] if args.compare or args.mode in ("pair", "merged") else None
    if args.prompt is not None:
        model, options = select(base, heads, duel, args.mode)
        print(generate(model, tok, args.prompt, args.max_new_tokens, **options))
        return
    path = args.output / "generation.json"
    if path.exists():
        raise FileExistsError(path)
    pad, eos = tok.token_to_id("<pad>"), tok.token_to_id("<eos>")
    valid = read_rows(args.data, load_sample(profile, args.data, identity), "valid")
    prompts, prompt_hash = prompt_rows(valid, pad, eos)
    results = compare(base, heads, duel, prompts, pad, eos)
    atomic_json(
        path,
        dict(
            binding=binding,
            trial=digest(args.output / "trial.json"),
            duel=digest(args.output / "duel.json"),
            prompts=prompt_hash,
            results=results,
        ),
    )


if __name__ == "__main__":
    p = parser(__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--compare", action="store_true")
    mode.add_argument("--prompt")
    p.add_argument("--mode", choices=MODES, default="dense")
    p.add_argument("--max-new-tokens", type=int, default=16)
    run(p.parse_args())
