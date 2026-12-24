# Can earlier English contexts improve the next prediction?

Freeze the 11-block Sora pilot. Look for earlier contexts ending at
position j. At position t, only consider j smaller than t. The token
after that context is already visible. Compare the two contexts using
cosine similarity at blocks 5 and 11. Also check the last one to four
tokens for exact matches.

A small network scores each occurrence from its distance, draft
probability, draft confidence, match lengths and similarities. A
separate choice with score zero keeps the draft. Normalize all choices
together. Assign the draft its share of probability and add each
occurrence's share to its successor token. Repeated suggestions add up.
The first token has no earlier context, so the draft keeps all mass.

Compare five heads with identical initial weights and training examples.
Each has 289 parameters. All see distance and draft statistics. The
lexical head uses exact matches only. The middle and last heads add
one block each. The both head adds both blocks. The states head sees
both blocks without exact matches. The primary comparison is both
against dense. The other heads test which information matters.

Measure held-out English log loss, fixes and regressions. Separate
targets that can be suggested from those that cannot. The latter can
lose probability even if the top prediction is unchanged. Use the
existing public question samples for a separate transfer check.
No benchmark questions or answers enter training.

## Fit the heads

Use the first 1,024 unused training windows after replaying the pilot's
shuffle. Each update uses four rows of 128 predictions. Fit all five
heads once on the same 131,072 targets per seed. Keep every dense weight
fixed. Each checkpoint belongs to one exact base and tokenizer.

```sh
python -m haru.context_fit --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/context-lab/1337
```

Repeat with 1338 in both paths. Use new output folders. The stored
training losses describe individual batches and cannot compare runs.

## Check English validation windows

```sh
python -m haru.context_measure --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/context-lab/1337
```

Shuffle validation rows with NumPy seed 671. Use rows 4096 through
4351 for 128 predictions each and the next 256 rows for 256 predictions
each. All heads see the same examples on both base seeds. These are
different samples, so the comparison across lengths also changes text.
Compute the paired standard error over window means. A target is
available if it follows at least one visible earlier context. The
first input token has no predecessor and cannot itself be suggested
unless it appears again. The two groups account for all targets.

## Score public questions

```sh
python -m haru.context_public --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/context-lab/1337 --exclude runs/haru4-data/exclude
```

Use the same two disjoint validation samples as the
[earlier comparison](intervention_results.md). Divide each answer's
summed log probability by its character count. Count changed selections,
fixes and regressions. The extra quarter condition mixes 25% of the
both head's distribution with 75% of the original draft. All weights
are frozen before either sample is scored. These local validation
samples use a different protocol from a full leaderboard evaluation.

Run again with `--prompt-only` to test the generation boundary on the
same questions. Each answer token can still depend on all earlier
answer tokens through the decoder. Only prompt tokens can supply
suggestions. Check the same dense control in both runs.

## Try it on a Sora prompt

```sh
python -m haru.inference --profile sora --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --context-head runs/context-lab/1337/both.pt --effort high --max-new-tokens 12 --prompt "The new telescope is called Aruna. The team will use the new telescope called"
```

The dense model always sees its full window. Only the reviewer's
search changes. Use none for the original dense logits, low for 16
earlier positions, medium for 64, high for 128 and xhigh for all visible
positions. This controls memory distance. No additional decoder block
runs. The English and public comparisons use xhigh. The heads trained
with windows of 128 predictions. Longer searches can overemphasize
repeated words. Generation computes similarities for the last query
only. The reviewer cannot be combined with the other review flags.

## Check greedy repetition

```sh
python -m haru.context_generation --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/context-lab/1337
```

Take the first 32 uninterrupted 48-token prefixes after row 4607 in
the same validation shuffle. Generate up to 32 tokens greedily, stopping
at the first end marker. Within each continuation count four-token
sequences after their first appearance. Count overlapping matches.
Compare the both head at xhigh with the original model. This small
check can expose repetition, but cannot establish writing quality.

The original experiment let the head suggest words from its own
continuation. Add `--prompt-only` to repeat the diagnostic with a
fixed boundary. The CLI generation command now uses this boundary.
Only words from the original prompt can supply extra probability.
The dense model and the query still see the entire generated text.
When the prompt leaves the context window, only dense decoding remains.

## Isolate the search distance

Run the English measurement command with `--sweep`. Use 128 more rows
at positions 5120 through 5247 of the validation shuffle. Compare all
efforts on these exact 32,768 targets with the same both head. Reuse
the dense pass and mask older candidates before normalization. The
dense row is effort none. Keep the definition of availability fixed
at the full window across all budgets.

## Check the same boundary on English continuations

Run the English measurement command with `--continuation`. Take 256
more validation rows at shuffled positions 5500 through 5755. Show
128 tokens, then score the next 128 using the true text up to each
prediction. Compare dense, unrestricted review and prompt-only review
using the same both head at xhigh. Availability still refers to the
full visible prefix. The prompt-only head can use a subset of it.
