# Does training the reviewer with Sora help?

We trained the full 11-block model with a quarter-strength edit from
either block five or the final block. Each reviewer adds 49,152 weights.
A third run trained the original 19,358,528-parameter dense model with
the same starting weights and examples. See the [protocol](joint_review.md)
for commands and the decision rule.

## Continuing the 100M-token pilots

Each run used 48 updates on 24,576 unused targets. All weights could
change. We compared the three models with their original pilot on the
same 32,768 English validation targets. These are 128 windows drawn from
the existing validation split. Lower negative log likelihood (NLL) is
better. The two seeds use the same validation rows.

| Model | NLL, seed 1337 | NLL, seed 1338 | Correct next tokens, 1337 / 1338 |
| --- | ---: | ---: | ---: |
| Original pilot | 3.332017 | 3.343382 | 12,097 / 11,947 |
| Continued dense | 3.330023 | 3.341647 | 12,095 / 11,936 |
| Block five, edit off | 3.330051 | 3.341728 | 12,093 / 11,944 |
| Block five, edit on | 3.330144 | 3.342162 | 12,082 / 11,923 |
| Final block, edit off | 3.330035 | 3.341559 | 12,091 / 11,939 |
| Final block, edit on | 3.330399 | 3.341793 | 12,084 / 11,930 |

All three continued models lowered NLL from the original pilot. Comparing
only with that pilot would give the edit credit for more training. Against
the continued dense control the block-five edit raised loss by 0.000121
and 0.000515. The final edit raised it by 0.000376 and 0.000145.
Neither reduced loss by the required 0.01. The differences are small
relative to the uncertainty across windows. These short runs cannot
establish a general penalty for training a reviewer.

### What happens when we turn on the edit?

These counts compare a trained reviewer with its own unedited prediction.
A fix gains a correct token. A regression loses one.

| Reviewer | Fixes / regressions, 1337 | Fixes / regressions, 1338 |
| --- | ---: | ---: |
| Block five | 41 / 52 | 82 / 103 |
| Final block | 46 / 53 | 60 / 69 |

Both reviewers lost more correct tokens than they gained on both seeds.
The unedited versions also failed to beat the continued dense control
consistently.

### When a fact changes

The earlier 80 English pairs cover color, place, ownership, state and
quantity. Each pair changes the right answer. The original pilots,
continued dense controls and both reviewers with edits on or off all got
both answers right on just **one pair out of 80**.

For seed 1337 the preference shifted in the right direction on 62 pairs
after continuation. For 1338 it did so on 49 pairs. Both values were
identical across all continued models. The original pilots scored 64 and
53. A small shift can leave the model picking the same option both times.
The edits did not change a single choice relative to continued dense.

See the reports for [1337](../results/joint/continue-1337/) and
[1338](../results/joint/continue-1338/). Training records include every
step loss and the hashes of local checkpoints. Evaluation hashes refer
to the original local training records before JSON formatting for Git.

## Training from random initialization

We trained all weights from the start for 96 updates per run. Each
model saw only 49,152 targets. The three arms started with exactly the
same first-batch loss within each seed. We held the resulting weights
fixed and evaluated two disjoint samples of 32,768 targets each. After
seeing the first seed, we added the second sample to check whether the
result depended on the chosen validation rows.

The table shows NLL changes relative to the independently trained dense
model. Negative values favor the experimental path. The dense losses
were 7.164789 and 7.138102 on the first sample, then 7.076555 and
7.056611 on the second sample.

| Path | First, 1337 | First, 1338 | Second, 1337 | Second, 1338 |
| --- | ---: | ---: | ---: | ---: |
| Block five, edit off | -0.055084 | -0.026220 | -0.045979 | -0.020369 |
| Block five, edit on | -0.037581 | -0.009985 | -0.043531 | -0.016072 |
| Final block, edit off | -0.018058 | +0.013002 | -0.002115 | +0.024434 |
| Final block, edit on | -0.024138 | -0.018213 | -0.022186 | -0.018771 |

With the block-five edit off, the trained backbone gained 87 and 311
correct tokens on the first sample and 89 and 217 on the second. The
paired standard errors of its NLL changes were 0.010207 and 0.003652
on the first sample, then 0.006448 and 0.003172. Turning that edit on
raised NLL relative to its own backbone in all four comparisons. This
makes a training-only use worth investigating. We noticed this result
after looking at the first sample. The two samples reuse the same
trained weights, so there are only two independent training seeds.

The primary block-five path with the edit on narrowly missed the 0.01
threshold on seed 1338. The final-block path with the edit on cleared
it in both samples but lost correct tokens on 1337. No result here
establishes an advantage after long training. The continuation study
started from different weights trained with a different optimizer.
It does not track these scratch models later in their training.

See [1337](../results/joint/scratch-1337/) and
[1338](../results/joint/scratch-1338/) for the training curves and
both evaluations.

## Public questions after continuation

We scored the same 640 development questions used in the earlier
[review experiments](intervention_results.md). Each task contributed
160 questions. The original pilot reproduced the earlier counts on each
task. The scratch models were too early in training for this comparison.

| Path | Correct, 1337 | Correct, 1338 |
| --- | ---: | ---: |
| Original pilot | 221 | 229 |
| Continued dense | 222 | 228 |
| Block five, edit off | 223 | 228 |
| Block five, edit on | 224 | 228 |
| Final block, edit off | 224 | 229 |
| Final block, edit on | 224 | 227 |

Relative to its own draft, the block-five edit fixed two answers and lost
one on 1337. It fixed one and lost one on 1338. The final edit changed
nothing on 1337 and lost two correct answers on 1338. The final-block
backbone with its edit disabled beat continued dense by two answers
and one answer. We compared several variants on previously used
questions, so those small differences are exploratory. See the scores
for [1337](../results/joint/continue-1337/public.json) and
[1338](../results/joint/continue-1338/public.json).

## Decision

Keep dense inference as the default. The most consistent early gain
came from training with the block-five branch and removing it at
inference. That variant needs only the original 19,358,528 parameters
when deployed. Its early improvement did not appear in the separate
continuation experiment. No test here measures a leaderboard rank.
