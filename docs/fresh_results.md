# Can fresh English examples reduce overfitting?

We ran the [predefined mix comparison](fresh_trial.md) on two Sora
pilots. Each continuation saw 96 training windows once. The starting
models had already processed 100,007,936 targets per seed. No weights
in the reference pilots changed.

## First draw

Each entry gives seed 1337 followed by 1338. Negative differences
mean lower loss than the continued dense control. Every validation
source contributed 64 windows or 16,384 next-token targets.

| Mix | Pilot validation | Education validation | June validation | Equal source mean |
| --- | ---: | ---: | ---: | ---: |
| Half | +0.001185 / -0.000852 | -0.001519 / -0.003933 | -0.003359 / -0.002091 | -0.001231 / -0.002292 |
| Fresh | +0.002130 / +0.001364 | -0.001909 / -0.004236 | -0.005213 / -0.003119 | -0.001664 / -0.001997 |

Half passed the initial screen on both seeds. Fresh missed the
pilot-source limit by 0.000130 on seed 1337. Both improved loss on
the two additional sources. The threshold is a practical screening
rule. It does not prove the two mixes differ. The estimated standard
errors of the source means for half were 0.000578 and 0.000650,
assuming independent windows across groups. Both seeds used the
same development panels.

## Fit to individual examples

Here the reference is the starting 100M-token pilot for each seed.
We evaluated the 96 rows used in an update and the other 96 rows
in the combined training pool. The latter are a diagnostic sample
whose source mix varies across arms.

| Mix | Change on fitted rows | Change on skipped rows |
| --- | ---: | ---: |
| Original | -0.165980 / -0.165880 | -0.002351 / -0.000169 |
| Half | -0.167060 / -0.168728 | -0.001996 / -0.001946 |
| Fresh | -0.166900 / -0.170076 | -0.001282 / +0.000092 |

Changing sources did little to narrow this difference. It changed
which text the model handled better. See the first draw for
[1337](../results/fresh/mix-1337.json) and
[1338](../results/fresh/mix-1338.json). The short run cannot
establish the best ratio for a full training run.

## Regularization on identical half-mix examples

Use the unchanged half run as the reference. This compares the
same 96 fitted windows and the same 49,152 validation targets.
Positive fit deltas mean the model learned those examples less
closely. Positive validation deltas indicate worse predictions.

| Change | Fitted loss delta | Mean validation delta | Net correct |
| --- | ---: | ---: | ---: |
| AdamW decay 0.1 | +0.000048 / +0.000044 | -0.000001 / -0.000004 | +3 / -5 |
| Readout dropout 5% | +0.004216 / +0.004157 | +0.000052 / +0.000548 | +8 / -17 |
| Reduce rate after 8 | +0.068951 / +0.069242 | +0.000794 / +0.000050 | -17 / -17 |
| Reduce rate after 24 | +0.042550 / +0.042661 | +0.000801 / +0.000132 | -12 / -2 |

The early rate reduction cut the gain on fitted examples by about
41% on both seeds. It also lost 17 correct validation predictions
on each seed. Higher weight decay barely changed loss during this
short run at a low learning rate. None cleared the transfer screen.
Keep the original settings for matched continuations. Longer runs
may need a different schedule.

We also reproduced the original mix losses and counted token
changes on the same forward passes. Relative to the dense control,
half fixed 340 / 385 errors and lost 310 / 357 correct tokens.
Fresh fixed 495 / 535 and lost 466 / 534. This gives half a net
gain of 30 / 28 and fresh a gain of 29 / 1. See
[1337](../results/fresh/variants-1337.json) and
[1338](../results/fresh/variants-1338.json).

## Second draw

We trained new dense and half runs on 96 windows per arm using
a separate draw. None of the selected pilot-source windows in
either draw matched a complete window seen by its starting model.
The extra sources were already checked against both pilot splits.
Each comparison kept one identical pilot-source row in each batch.

| Seed | Pilot validation | Education validation | June validation | Equal source mean | Net correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1337 | -0.001111 | -0.001774 | -0.003063 | -0.001983 | +48 |
| 1338 | -0.001037 | -0.001823 | -0.005792 | -0.002884 | +6 |

Half passed on both seeds again. The second draw fixed 359 / 305
errors and lost 311 / 299 correct tokens. The score changes are
small relative to the number of changed answers. The common
validation panels isolate training variation but cannot serve
as independent confirmation on unseen validation data. See
[1337](../results/fresh/repeat-1337.json) and
[1338](../results/fresh/repeat-1338.json).

## Exposure to exact phrases

We checked the short training draws for
[1337](../results/fresh/overlap-1337.json) and
[1338](../results/fresh/overlap-1338.json) against all three panels.
The two counts per source are matching span positions and affected
validation windows. There were at most five matching eight-token
positions per run and no matching 13-token spans. We checked those
counts a second time with the [window scanner](../haru/window_overlap.py).

The [100M-token exposure check](../results/fresh/pilot-overlap.json)
found shared phrases in the earlier training data. The numbers below
count affected validation windows out of 64 per source for seeds
1337 and 1338. Each window counts once per width.

| Width | Pilot | Education | June |
| --- | ---: | ---: | ---: |
| 8 tokens | 43 / 43 | 50 / 51 | 51 / 51 |
| 13 tokens | 10 / 10 | 10 / 9 | 6 / 6 |
| 32 tokens | 0 / 0 | 1 / 1 | 0 / 0 |

A shared phrase can be ordinary language. These matches alone do
not establish memorization. The test misses paraphrases and
matches that cross a window boundary.

## Recheck after excluding shared phrases

As a sensitivity check after seeing the overlap counts, remove any
validation window containing a 13-token span from either starting
pilot's training rows. The [excluded positions](../results/fresh/excluded-13.json)
are zero-based within each panel in its original sample order.
This removes 10 pilot, 10 education and 6 June windows. All four
comparisons now use the same 166 windows and 42,496 targets.

Run the ordinary dense scorer on the remaining windows for each
matched pair. Keep the original equal weighting across sources
despite the unequal window counts. Each loss delta is half minus
its own original-source control. The standard error combines
the three source errors in quadrature and divides by three.

| Training draw | Seed | Mean loss delta | Paired standard error | Net correct |
| --- | ---: | ---: | ---: | ---: |
| First | 1337 | -0.001710 | 0.000622 | +40 |
| First | 1338 | -0.002039 | 0.000675 | +20 |
| Second | 1337 | -0.002000 | 0.000624 | +32 |
| Second | 1338 | -0.003295 | 0.000586 | +13 |

All four comparisons still passed the screen. The accuracy gains
range from 0.031 to 0.094 percentage points. They are small and
the same panels were reused. This check cannot establish a gain
on reasoning benchmarks or a leaderboard rank. See the filtered
reports for [1337](../results/fresh/filtered-1337.json) and
[1338](../results/fresh/filtered-1338.json).

Carry the half mix forward as a candidate for a longer pilot with a
fresh validation panel. Keep the ordinary 11-block dense model.
The current runs give no reason to change the default training
schedule or adopt the mix for full pretraining yet.
