"""Score local Haru pilot checkpoints with the zero-shot LM Evaluation Harness."""

import argparse
import hashlib
from pathlib import Path

import torch
from lm_eval import simple_evaluate
from lm_eval.api.model import TemplateLM
from tokenizers import Tokenizer

from haru.runtime import atomic_json
from haru.v4_model import Config, Decoder

TASKS = ("hellaswag", "arc_easy", "arc_challenge", "piqa")


class PilotLM(TemplateLM):
    def __init__(self, model, tokenizer, batch_size=4):
        super().__init__()
        if tokenizer.get_vocab_size() != model.cfg.vocab or batch_size < 1:
            raise ValueError("Check tokenizer size and batch size")
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.context = min(512, model.cfg.context)

    @property
    def eot_token_id(self):
        return self.tokenizer.token_to_id("<eos>")

    def tok_encode(self, string, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=False).ids

    @torch.inference_mode()
    def _loglikelihood_tokens(self, requests, **kwargs):
        device = next(self.model.parameters()).device
        results = []
        for start in range(0, len(requests), self.batch_size):
            group = requests[start : start + self.batch_size]
            rows = []
            for _, prefix, answer in group:
                if not prefix or not 0 < len(answer) <= self.context:
                    raise ValueError("Need a nonempty prefix and an answer that fits the context")
                rows.append((prefix + answer)[-self.context - 1 :])
            width = max(map(len, rows))
            ids = torch.tensor([r + [0] * (width - len(r)) for r in rows], device=device)
            logits = self.model(ids[:, :-1])
            for i, (_, _, answer) in enumerate(group):
                end = len(rows[i]) - 1
                pred = logits[i, end - len(answer) : end]
                target = ids[i, end - len(answer) + 1 : end + 1]
                score = pred.log_softmax(-1).gather(1, target[:, None]).sum()
                results.append((float(score), bool((pred.argmax(-1) == target).all())))
        return results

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
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = p.parse_args()
    state = torch.load(args.model, map_location="cpu", weights_only=True)
    if state.get("tokenizer_sha256"):
        with args.tokenizer.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != state["tokenizer_sha256"]:
                raise ValueError("The supplied tokenizer does not match the training checkpoint")
    model = Decoder(Config(**state["config"]))
    model.load_state_dict(state["model"])
    lm = PilotLM(model.to(args.device), Tokenizer.from_file(str(args.tokenizer)))
    report = simple_evaluate(model=lm, tasks=args.tasks, num_fewshot=0, limit=args.limit, log_samples=False)
    atomic_json(
        args.output,
        {
            "checkpoint": str(args.model),
            "limit": args.limit,
            "context": lm.context,
            "num_fewshot": 0,
            "results": report["results"],
            "n_samples": report["n-samples"],
        },
    )


if __name__ == "__main__":
    main()
