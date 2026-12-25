# Korean span memory for Haru

The experimental reader learns which noun phrase to copy from a short Korean passage.
It has 481 trainable parameters. Fitting it leaves the decoder and the review weights unchanged.
Its checkpoint records the identity of the decoder and the tokenizer used for the experiment.

## Train locally

Run this command from the repository root. Choose an unused output path.

```powershell
python -m haru.span_fit --profile haru_large --base runs/haru_large-main/best.pt --tokenizer runs/haru-screened/tokenizer.json --output runs/span-memory/large-v2.pt
```

The default run uses seed 73, 3,200 synthetic examples and 400 AdamW updates.
Practice mixes purchases, places, corrections, indirect references, missing keys and unrelated questions.
The second reader gets thirteen features per mention. These describe Korean particles, overlap with
the question and the last clause, whether a later clause mentions the same key, and other
surface cues. The training target is a source position or a separate choice to defer.
No prompt or expected answer from the diagnostic panels is used as a training example.
The first reader failed on multiple actions by the same person and on locations
after the subject. The second reader learns from both patterns. It compares the
first syllable of the action without its final consonant across verb forms.
This heuristic can conflate verbs. The version check rejects older reader weights.

## Limits

The parser assumes a short topic or location followed by a noun phrase. It uses Korean
suffixes and punctuation, so complex clauses, ambiguous names, transfers between people
and unrelated facts about the same person can confuse it. A later mention may replace an
earlier one even if they describe different relations. A maximum source probability below
0.90 leaves the decoder in charge. That threshold is a heuristic. It has no calibration guarantee.
The reader does not learn new world knowledge or check the rest of the answer.

## Generate and compare

Add `--span-memory runs/span-memory/large-v2.pt` to `python -m haru.inference` with
the same profile, base and tokenizer. This works with or without the matching
`--review` file. Effort controls review passes independently of the reader.
Omit the memory flag to reproduce the original decoder. The reader mixes source
tokens into the next-token distribution while the generated prefix still matches.

```powershell
python -m checks.span_trial --memory runs/span-memory/large-v2.pt --review runs/prompt-review/haru_large/review.pt --output runs/span-memory/eval-v2
```

The comparison saves raw local outputs and aggregate scores. Each prompt gets 12 greedy
tokens or stops at the end token. A mention hit requires the expected noun and excludes
the other noun in the first 16 stripped characters. A strict pair requires two hits.
A hit can still deny the answer. Read the text before interpreting a change in this score.
