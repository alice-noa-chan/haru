# Can a second opinion improve the ranking of likely words?

See the [two-seed results](candidate_results.md) for the English,
question answering and generation comparisons.

Use the frozen Sora pilots that have seen 100M English tokens. The
draft still reads the entire visible prefix. A small reviewer can
redistribute the probability already assigned to the leading 16 tokens.
It cannot promote an answer outside those 16 or change the total
probability assigned to the rest of the vocabulary.

Every version sees rank, draft score, peak, distance from the peak
and entropy. Six versions have identical parameter counts. They use
different subsets of the following information.

| Name | Additional information |
| --- | --- |
| draft | None |
| near | Occurrences in the last 16 visible tokens |
| far | Occurrences before those 16 tokens |
| split | Both distance ranges in separate fields |
| layers | Relative scores from blocks 4, 7 and 10 |
| combined | Both distance ranges and all three earlier layers |

For each range, measure count, recency, matching previous tokens and
the best cosine similarity between the current final state and the
state just before an earlier occurrence. The intermediate scores use
the shared final normalization and embedding. Subtract the score of
the draft winner at that layer. The main model retains its normal
causal attention. The distance split applies to the reviewer only.

A separate network estimates the chance that the dense winner is
wrong. The optional guard allows an edit only when this probability
exceeds one half. Compare this choice with always applying the same
learned correction. Correctly predicting a mistake does not guarantee
that the proposed alternative is better.

## Fit six matched reviewers

```sh
python -m haru.candidate_trial --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/candidate-lab/1337
```

Repeat with 1338 in both paths. After skipping the original training
shuffle, use unused windows 6400 through 6655 for training. Use rows
6400 through 6527 from the separate validation split shuffled with
seed 671. Each window supplies 128 targets. Cache only candidate
features and the labels needed to measure the change from dense.
All six reviewers start with identical parameters and see the same
four shuffled epochs. Train one network on next-token log probability
and the other on binary prediction error. They have no shared weights.

Labels outside the top 16 have no effect on the correction loss.
They still count as errors for the risk model. Compare its mean
squared probability error (Brier score) with always predicting the
training error rate. Lower is better. The primary comparison uses
the combined head with the guard enabled. Report always-on corrections
and all five controls separately.

## Check transfer to validation questions

```sh
python -m haru.candidate_public --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/candidate-lab/1337 --exclude runs/haru4-data/exclude
```

Check each trained head against its original checkpoint, tokenizer,
source mask and weight hash. Reuse the same 512 questions as the
[peer study](peer_results.md). Score each answer token from its visible
prefix. Use summed log probability divided by answer character count.
Record changes, fixes and regressions against the same frozen dense
predictions. The gate count tells how many positions allow an edit,
including cases where the correct token was outside the top 16.
This is an exploratory local sample and cannot establish a rank.

## Check free generation

```sh
python -m haru.candidate_generation --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/candidate-lab/1337
```

Reuse the peer study's 16 English prefixes of 48 tokens. Let each
model choose its own next 16 tokens greedily. Suppress padding and
stop counting at the first end marker. Compare the guarded draft
control, the guarded combined head and the same head without the
guard. Count repeated four-token phrases within each continuation.
A lower count can also come from ending earlier, so check the
number of generated tokens and available phrases together.

## Protect first occurrences

```sh
python -m haru.candidate_groups --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/candidate-lab/1337
```

The first seed gained correct predictions on repeated tokens and
lost correct predictions on first occurrences. To test a fix, keep
the same combined head and use separate probability budgets for
candidates that have and have not appeared in the visible prefix.
Each group keeps its original probability mass. The reviewer can
still change the top choice. It never sees the true target.

Use validation rows 6656 through 6783 in the same shuffle, separate
from the initial comparison. Compare the guarded versions first.
Check whether grouping reduces losses on first occurrences while
retaining a lower overall NLL than dense on both seeds. Also report
both versions without the guard. Use `grouped=True` on the candidate
decoder to apply this rule. It adds no parameters.

## Repeat the question comparison

Run the candidate public command above with `--replicate`. This
writes `replication.json` and leaves the initial report intact.
The unguarded split head gained one question on each seed in the
first sample. Keep it fixed as the main comparison for this repeat.
Use the other 160 questions per task from the earlier peer comparison.
The first sample excludes those rows. Also score the combined head
with shared and separate probability budgets, with and without the
guard. Treat those additional comparisons as exploratory.
