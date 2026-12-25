"""Score local Haru pilot checkpoints with the zero-shot LM Evaluation Harness."""

import argparse
from pathlib import Path

import torch
from lm_eval import simple_evaluate
from lm_eval.api.model import TemplateLM
from tokenizers import Tokenizer

from haru.answer_scores import score_answers
from haru.inference import add_review_options, review_options
from haru.profiles import checkpoint_decoder, load_profile
from haru.reasoning_io import digest, load_base, load_review
from haru.runtime import atomic_json

TASKS = ("hellaswag", "arc_easy", "arc_challenge", "piqa")


class PilotLM(TemplateLM):
    def __init__(self, model, tokenizer, batch_size=4, *, reasoning=None):
        super().__init__()
        if tokenizer.get_vocab_size() != model.cfg.vocab or batch_size < 1:
            raise ValueError("Check tokenizer size and batch size")
        self.model = model.eval()
        self.reasoning = reasoning or {}
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.context = min(512, model.cfg.context)

    @property
    def eot_token_id(self):
        return self.tokenizer.token_to_id("<eos>")

    def tok_encode(self, string, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=False).ids

    def _loglikelihood_tokens(self, requests, **kwargs):
        pairs = [(prefix, answer) for _, prefix, answer in requests]
        return score_answers(self.model, pairs, self.batch_size, reasoning=self.reasoning)

    def generate_until(self, requests, **kwargs):
        raise NotImplementedError("The pilot supports multiple choice only")

    def loglikelihood_rolling(self, requests, **kwargs):
        raise NotImplementedError("The pilot supports multiple choice only")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--limit", type=int)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    add_review_options(p)
    args = p.parse_args()
    options = review_options(p, args)
    if args.review:
        base, _, binding = load_base(load_profile("sora"), args.model, args.tokenizer)
        model = load_review(base, binding, args.review)
    else:
        state = torch.load(args.model, map_location="cpu", weights_only=True)
        if state.get("tokenizer_sha256") and digest(args.tokenizer) != state["tokenizer_sha256"]:
            raise ValueError("The supplied tokenizer does not match the training checkpoint")
        identity = state.get("identity", {"config": state["config"]})
        if identity["config"] != state["config"]:
            raise ValueError("Checkpoint configuration differs from its training identity")
        model = checkpoint_decoder(identity)
        model.load_state_dict(state["model"])
    lm = PilotLM(model.to(args.device), Tokenizer.from_file(str(args.tokenizer)), args.batch_size, reasoning=options)
    report = simple_evaluate(model=lm, tasks=args.tasks, num_fewshot=0, limit=args.limit, log_samples=False)
    atomic_json(
        args.output,
        {
            "checkpoint": str(args.model),
            "reasoning": options,
            "review_sha256": digest(args.review) if args.review else None,
            "limit": args.limit,
            "context": lm.context,
            "num_fewshot": 0,
            "results": report["results"],
            "n_samples": report["n-samples"],
        },
    )


if __name__ == "__main__":
    main()
