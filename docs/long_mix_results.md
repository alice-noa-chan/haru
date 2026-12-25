# Does the half mix still help at 192 updates?

Yes, on both seeds under the [predefined check](fresh_long.md).
The improvement came mostly from the education and June panels.
The original-source continuation kept a small advantage on pilot
text. These comparisons used 98,304 extra targets per run, after
100,007,936 targets in each starting pilot.

## Same checkpoints and validation rows

We excluded the earlier development panels and screened every
candidate for shared 13-token phrases across all three training
files. Both arms started from the same 19,358,528-parameter
checkpoint for each seed. Both kept the same AdamW state through
all 192 updates within a run. Each arm had its own optimizer.
All 384 original-source windows per seed were distinct and had
no full-window match among the earlier pilot and reserved rows.

The table shows the mean next-token loss for half minus the loss
for the original-source continuation. Each source has 32 windows
or 8,192 targets. Negative values favor half. Net correct counts
are over all 24,576 targets per seed.

| Update | Seed 1337 | Seed 1338 | Mean | 95% window interval | Net correct, 1337 / 1338 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 48 | +0.000470 | -0.001243 | -0.000387 | -0.001562 to +0.000791 | -2 / +8 |
| 96 | -0.000134 | -0.002463 | -0.001298 | -0.002761 to +0.000125 | +7 / +22 |
| 192 | -0.004055 | -0.007304 | -0.005679 | -0.007613 to -0.003724 | +10 / +53 |

Neither early checkpoint passed the source regression limit on
either seed. Both passed at the planned endpoint. The
[intervals](../results/long-mix/intervals.json) pair each window
across seeds and resample within sources. They describe variation
across these windows under the two observed seeds. They cannot
establish how other training runs would behave.

## What changed by source?

The first two numeric columns compare the final models. The last
two compare half against its own starting checkpoint. Lower loss
is better in both comparisons.

| Validation text | Half vs control 1337 | Half vs control 1338 | Half vs start 1337 | Half vs start 1338 |
| --- | ---: | ---: | ---: | ---: |
| Pilot | +0.001443 | +0.001095 | -0.005426 | -0.004403 |
| Education | -0.003548 | -0.008941 | -0.009152 | -0.004552 |
| June | -0.010060 | -0.014066 | -0.011077 | -0.010593 |

The half mix improved all three sources relative to its starting
weights. On seed 1338 the original-source model gained on pilot
text but lost ground on both web panels. Against that control the
half mix fixed 267 mistakes and lost 214 correct predictions.
On seed 1337 it fixed 225 and lost 215.

## Fit to training examples

The first 24 common training windows improved by 0.21255 and
0.20357 under half. The final 24 improved by 0.12197 and 0.12049.
Mean validation loss improved by only 0.00855 and 0.00652 from
the starting weights. That large gap persisted. The validation
measurements do not show a sustained deterioration for half.
Training examples alone would overstate the transferable gain.

See the schedule and checkpoint hashes, per-window changes and
training curves for [1337](../results/long-mix/long-1337.json) and
[1338](../results/long-mix/long-1338.json).

## Separate May documents

The [source record](../results/long-mix/may-source.json) describes the
1,024 evaluation-only documents. All came from hosts absent from the
June sample. We used the [reserved subset](../results/long-mix/may-panel.json)
of 128 hosts once at the endpoint. The sample supplies 32,768 targets.
Each comparison below uses the same rows. The starting pilots had
never trained on this May file.

| Seed | Starting NLL | Original-source NLL | Half NLL | Half minus control | Net correct vs control |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1337 | 3.399749 | 3.399302 | 3.390701 | -0.008600 | -7 |
| 1338 | 3.419418 | 3.423694 | 3.407936 | -0.015758 | +47 |

Across seeds the mean loss change was -0.012179. The paired
window interval was -0.014116 to -0.010339. Half assigned more
probability to the correct token on average in log space. Its
most likely token did not improve consistently. It fixed 325 / 374
errors while losing 332 / 327 correct predictions.

## Can the original peer help on these hosts?

We scored all five effort levels on the same May targets with
the original frozen pilots and their matching peer weights. Each
pair of numbers gives seed 1337 followed by seed 1338. The reference
is the starting pilot at effort none. The final continuations were
evaluated without the peer.

| Effort | Peer passes | Loss change | Net correct | Suggestions accepted |
| --- | ---: | ---: | ---: | ---: |
| none | 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| low | 1 | -0.000258 / +0.000300 | -1 / +18 | 2,325 / 9,207 |
| medium | 2 | -0.000081 / +0.000068 | +3 / +22 | 3,734 / 9,725 |
| high | 4 | -0.000052 / +0.000179 | +1 / +18 | 8,382 / 9,321 |
| xhigh | 8 | +0.000647 / +0.000008 | +4 / +17 | 16,535 / 9,752 |

Medium gained a few correct predictions on both seeds. Its loss
change was smaller than one paired standard error on each. More
passes did not reliably improve either metric. These are English
next-token tests. They do not measure multi-step reasoning.
See the May reports for [1337](../results/long-mix/may-1337.json)
and [1338](../results/long-mix/may-1338.json).

## Decision

Keep the half mix for the next pilot and keep dense inference as
the default. The 192 updates favor this mix on web text. This short
continuation cannot establish the best recipe for pretraining from
scratch or predict leaderboard placement. Keep these May rows out
of future training and use a new sample for the final evaluation.
