# Can a direct comparison improve the first choice?

The [results](duel_results.md) cover the fresh English windows,
both public samples and the matched generation check.

In the [width trial](width_review.md) the combined 32 reviewer
occasionally promoted a candidate ranked 17 through 32 to first
place. None of those promotions matched the target. This follow-up
tests the narrower choice between the original first and second
candidates on separate validation rows.

The comparison takes both candidates' features together. A small
network adjusts the second token's log odds relative to the first.
It keeps their total probability fixed. The two tokens can also
share the probability assigned to them by the combined 32 reviewer.
In that case all other scores stay exactly as the wide reviewer
set them. The pair is selected from the original dense ranking.

Fit three equal-size versions using only draft statistics, adding
context, or adding both context and earlier layers. The main check
is whether the combined pair alone improves the number of correct
tokens over dense on two fresh validation slices for both seeds.
Also report the combined pair after the wide edit. Use the same
decision for all targets without checking whether the true token
belongs to the pair at inference.

## Train and evaluate

```sh
python -m haru.duel_trial --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/width-lab/1337
```

Use the saved width experiment for the matching seed. Repeat with
1338 in both paths. Keep training examples where the correct token
is first or second in the dense ranking. Add a learned adjustment
to the dense log odds and train with binary cross entropy for four
epochs. Keep the wide head frozen.

Use rows 7552 through 7807 of validation shuffle 671, divided into
two samples of 128 windows. Score all 128 targets in each window,
including targets outside the pair. Report corrections and new
errors relative to the original dense winner.

## Check transfer to questions

```sh
python -m haru.duel_public --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/width-lab/1337 --exclude runs/haru4-data/exclude
```

Run again with `--replicate` for the second sample. Both reviewers
use the [same question scorer](width_review.md). Check the recorded
pair weights against the exact width trial before loading. Compare
the pair alone and the merged policy with the original wide head.
The earlier width experiment already used these questions.

## Generate with a fitted head

```sh
python -m haru.width_generate --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/width-lab/1337 --mode pair --prompt "The sky is" --max-new-tokens 16
```

Use `dense`, `combined_16`, `combined_32`, `pair` or `merged`.
Dense is the default. The two combined modes use the unconditional
edit from the width experiment. Replace the mode and prompt options
with `--compare` to run all five on the same 16 English prefixes used
in the previous generation studies. Count repeated four-token spans
within each continuation of up to 16 tokens.
