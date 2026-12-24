# Learning when to accept a review

See the [measured results](intervention_results.md) for accuracy,
latency and the replication on a separate set of questions.

The earlier [copying checks](pilot_results.md#when-copying-gives-the-wrong-answer)
found two ways to lose a correct answer. An unrelated word can appear twice,
or a question can require an answer absent from the prompt. This study trains
a decision on frozen Sora checkpoints and measures both errors.

## Data separation

Use the original English sample with the two eleven-muon seeds. Skip the
first 4,984 unused training rows reserved by earlier experiments. Take the
next 128 rows to fit the decision and 64 more to choose cutoffs. Reserve
128 validation windows after the 1,024 prefixes used in the reader studies.
Evaluate the first 96 targets of each selected English window. Count every
position, including those with weak or conflicting evidence.

Practice includes direct questions, irrelevant mentions, reversed facts,
swaps and changes in quantity. Calibration uses separate names. Retest the
earlier object and coin examples. Four new matched sets ask about unseen
roles and objects. The clean and noise versions preserve the answer.
An explicit update or a trade changes the answer. All new sets have 48
groups with four questions each. Report correct individual choices and
complete groups separately. The candidate list and the true next token
are available only when constructing supervision or scoring decisions.

All runs here used three CPU threads. Use fresh output directories. No command starts
full training or changes the original model files.

## Freeze both predictions

```sh
python -m haru.gate_cache --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --reader runs/order-1337/mixed.pt --output runs/gate-1337
```

Repeat with seed 1338. The cache records the final dense state and
statistics of the competing predictions. A causal mask hides every
position past the query, including any answer tokens in the same batch.
Only after predicting do we compute losses and correctness at strengths
0, 0.25, 0.5 and 1. These scale the logit change from the association
reader. These fractions are independent of the recurrent effort setting.
The cache is local and contains no model updates.

## Intervention policies

Run `python -m haru.gate_trial --cache runs/gate-1337 --output runs/decisions-1337-233`.
Repeat for 1338. Use `--seed 997 --output runs/decisions-1337-997` to repeat the decision
fit with different initialization and batches. Each fit takes 320 steps.
A mixed batch has 96 ordinary targets and 32 practice questions.

| Policy | Information and supervision |
| --- | --- |
| miss | Predict a wrong dense top token |
| stats | Linear model on 20 prediction and source statistics |
| prior | Decide before consulting the reader, using only the dense state and eight statistics |
| benefit | Compare both predictions and use the dense state |
| natural | Train the risk policy only on ordinary text |
| risk | Triple the weight of harmful proposals |
| strength | Choose one of four strengths with twice the penalty on harm |

For benefit labels add the reduction in negative log likelihood, clipped
to four nats in either direction, to the change in top-1 correctness.
A gain over 0.02 is positive. Weight labels by 0.1 plus absolute gain.
The strength model favors smaller changes on near ties.

Compare raw decisions at 0.5 and calibrated decisions. Choose cutoffs
on separate examples. Allow at most 2% of calibration English positions
to change strength, an average loss increase of 0.001 and at most two
more regressions than fixes. Among eligible cutoffs maximize practice
fixes minus twice the regressions on calibration questions. Break ties
by unrestricted top-1 count, English loss and then higher cutoff.
A policy that accepts nothing is a fallback and counts as no gain.
The primary learned policy is risk. Compare it to dense, unconditional
review, the previous confidence cutoff and the other learned policies.
No benchmark items are used to fit the gates or choose cutoffs.

## Earlier context and matched decisions

Run `python -m haru.context_trial` with the same base, reader and data
as the cache command and a fresh `--output runs/context-1337`. Repeat
for the other base. Use two gate seeds for all four variants.

Keep the risk objective fixed. Compare the final state against the final
state plus the mean normalized state of block five over the causal prefix.
Independently replace the 640 place prompts with 320 matched pairs.
Only the intervening event changes within a pair. Keep the arithmetic
rows. All four arms use the same matched calibration set. The original
evaluation sets motivated this follow-up. Three more forms use unseen
names, places and event wording. They test keeping a location, going
to the other location and ignoring an unrelated phone call.

## Route the existing hybrid reviewer

The association reader makes one copy proposal. In a separate test,
a depth policy uses the output of dense block nine to select zero, one,
two, four or eight hybrid passes. The decoder freezes individual states
at the predicted depth. The last two blocks process the actual mixture
of depths once. The code still runs full-window attention as long as
one token in the batch remains active. Report the mean requested depth
and the maximum executed depth separately. A fixed route must reproduce
the original logits at each of the five budgets.

Run `python -m haru.depth_trial --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --review runs/sora-review-120/review.pt --output runs/depth-1337`.
For seed 1338 use its base and the matching review from sora-review-120-b.

Train one policy to predict the lowest-loss depth, and one to predict
the change in next-token loss at each depth. Scale gains by 100 and
clip them to five units in either direction. Each policy takes 240
updates. Compare a free choice with a per-pass penalty selected for
minimum fixed-path loss under a mean budget of two calibration passes.
Recompute every routed test prediction with its actual earlier states.
Use the same English rows as the other decisions. Compare with fixed
depths and the original adaptive gate. Time seven runs after warmup on
one 96-token window. Only the last position is projected for timing.

### Live timing

Use `python -m haru.gate_timing` with the same base, tokenizer and reader
as the public decision check. Pass the matching hybrid weights with
`--review`, the gain policy with `--policy` and a fresh JSON path with
`--output`. Time 27 independent 96-token prefixes on CPU. Run each arm
once to warm up. Rotate the nine paths across prefixes and report the
median paired latency ratio to dense. This includes the entire forward
pass and projects the last position. It excludes loading and tokenization.
The prior-only decision skips the reader on rejected prefixes. Decisions
that compare both predictions always pay for the proposal.

## Separate English confirmation

For example run `python -m haru.gate_confirm --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --data runs/haru4-data/clean --reader runs/order-1337/mixed.pt --output runs/confirm-1337` after the context trial. Repeat for both seeds.

Use rows 1152 through 1407 of the same seeded validation shuffle.
These windows do not overlap the earlier gate test. Keep the saved
policies fixed. Also cap accepted changes at one quarter and fit a new
binary policy directly to the loss difference from quarter edits on
the original English training rows. Select its cutoff by calibration
loss. Report the standard error across 256 window means. Separate
the number of dense errors recoverable by any of the three strengths
from the results a live policy achieves. That upper bound uses the
answer and cannot be used for prediction.

## Can the reviewer propose a missing token?

Run `python -m haru.vocab_trial --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --reader runs/order-1337/mixed.pt --output runs/vocab-1337` after confirmation. Repeat for seed 1338.

Two equal-size rank-64 projections read either the normalized fifth block
or the final state. They add bounded hidden corrections before the tied
vocabulary projection. Each starts at zero correction, trains on a separate
256 unused windows and takes 128 updates. The dense weights never change.
Use the original English gate fit and calibration rows to learn when to
apply one quarter or all of a proposal. Keep gate seed 233 fixed for this
comparison. Score the next 256 validation windows after confirmation.
Count improvements and regressions when the gold token is absent from
the visible prefix. Such a token can never be promoted by a copy-only edit.

To repeat the public comparison, run the gate transfer command with
`haru.vocab_transfer` as the module and `runs/vocab-1337/public.json`
as the output. Use the corresponding files for 1338. The test checks
weak copying as well as both vocabulary readers. In the JSON, actions
1 and 3 apply quarter and full corrections respectively. Copy policies
use their gate seeds as suffixes. Reusing the same 640 items is a
diagnostic comparison and supplies no new independent benchmark sample.

The fifth-block quarter edit gained one answer on each base seed in
the first comparison. Use that fixed variant as the primary replication
candidate. Add `--confirm` and save to `runs/vocab-1337/replication.json`
and the corresponding seed 1338 folder. Keep every weight and cutoff
unchanged. Draw 128 rows per task with seed 4141 after removing the 160
rows and both earlier 128-row samples where applicable. Keep all other
arms in the reports for comparison. These indices are separate from
the intervention screen. The historical full pilot previously scored
the PIQA and HellaSwag validation splits.

## Transfer without refitting

Run `python -m haru.gate_transfer --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --reader runs/order-1337/mixed.pt --exclude runs/haru4-data/exclude --output runs/context-1337/public.json`.
Keep both gate fits under decisions-1337-233 and decisions-1337-997 in
runs. The context fit is in context-1337. Use the equivalent paths for 1338.

Use 160 validation questions each from ARC-Easy, ARC-Challenge, PIQA and
HellaSwag. Remove the earlier two 128-item subsets for ARC-Easy and PIQA.
The existing full pilot evaluation already saw PIQA and HellaSwag validation.
These are internal comparisons. Use the same sample and character-normalized
answer likelihood for all arms. Verify that scoring a padded batch matches
predicting each token from its own prefix. Decisions are made before the
answer token reaches the scorer.

The English runs showed that one expensive token can keep all other
tokens in a batch active. Compare fixed one-pass and two-pass hybrid
review with the gain predictor capped at two. The cap is applied before
choosing the best eligible depth. Use the same 160 validation items per
task. The recorded accepted count measures requested passes above zero
at answer positions. Earlier positions can still influence those answers.

```sh
python -m haru.depth_transfer --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --review runs/sora-review-120/review.pt --policy runs/depth-1337/gain.pt --exclude runs/haru4-data/exclude --output runs/depth-1337/public.json
```
