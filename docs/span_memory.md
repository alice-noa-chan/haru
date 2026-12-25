# Korean span memory for Haru

The experimental reader learns which noun phrase to copy from a short Korean passage.
It has 417 trainable parameters. Fitting it leaves the decoder and the review weights unchanged.
Its checkpoint records the identity of the decoder and the tokenizer used for the experiment.

## Train locally

Run this command from the repository root. Choose an unused output path.

```powershell
python -m haru.span_fit --profile haru_large --base runs/haru_large-main/best.pt --tokenizer runs/haru-screened/tokenizer.json --output runs/span-memory/large.pt
```

The default run uses seed 73, 3,200 synthetic examples and 400 AdamW updates.
Practice mixes purchases, places, corrections, indirect references, missing keys and unrelated questions.
The reader gets eleven features per mention. These describe Korean particles, overlap with
the question and the last clause, whether a later clause mentions the same key, and other
surface cues. The training target is a source position or a separate choice to defer.
No prompt or expected answer from the diagnostic panels is used as a training example.

## Limits

The parser assumes a short topic or location followed by a noun phrase. It uses Korean
suffixes and punctuation, so complex clauses, ambiguous names, transfers between people
and unrelated facts about the same person can confuse it. A later mention may replace an
earlier one even if they describe different relations. A maximum source probability below
0.90 leaves the decoder in charge. That threshold is a heuristic. It has no calibration guarantee.
The reader does not learn new world knowledge or check the rest of the answer.
