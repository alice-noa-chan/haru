"""Generate with the value rules or compare greedy continuations across efforts."""

from tokenizers import Tokenizer

from haru.architecture.reasoning import EFFORTS
from haru.architecture.value import ValueDecoder
from haru.candidate_generation import prompt_rows
from haru.context_generation import continuations, summarize
from haru.inference import generate
from haru.profiles import load_profile
from haru.reasoning_io import digest, load_sample
from haru.runtime import atomic_json
from haru.v4_pilot import read_rows
from haru.value_data import inputs, parser
from haru.value_public import load_rules


def compare(model, prompts, pad, eos):
    reference = continuations(model, prompts, "none", pad, eos, 16)
    results = {"none": summarize(reference, reference)}
    for effort in EFFORTS:
        if effort != "none":
            rows = continuations(model, prompts, effort, pad, eos, 16)
            results[effort] = summarize(rows, reference)
            print(effort, results[effort]["changed"], results[effort]["repeated"], flush=True)
    return results


def run(args):
    base, head, identity, info = inputs(args)
    review, _ = load_rules(args.output, head, info)
    model = ValueDecoder(base, review).eval()
    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    if args.prompt is not None:
        print(generate(model, tok, args.prompt, args.max_new_tokens, effort=args.effort))
        return
    output = args.output / "generation.json"
    if output.exists():
        raise FileExistsError(output)
    pad, eos = tok.token_to_id("<pad>"), tok.token_to_id("<eos>")
    valid = read_rows(args.data, load_sample(load_profile("sora"), args.data, identity), "valid")
    prompts, prompt_hash = prompt_rows(valid, pad, eos)
    results = compare(model, prompts, pad, eos)
    atomic_json(output, dict(info=info, trial=digest(args.output / "trial.json"), prompts=prompt_hash, results=results))


if __name__ == "__main__":
    p = parser(__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prompt")
    mode.add_argument("--compare", action="store_true")
    p.add_argument("--effort", choices=EFFORTS, default="none")
    p.add_argument("--max-new-tokens", type=int, default=16)
    run(p.parse_args())
