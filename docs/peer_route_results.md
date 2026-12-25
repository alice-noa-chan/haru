# Can a cheap decision save peer work?

The [depth router](peer_route.md) reduced decoding time relative
to fixed two-pass and eight-pass peer inference on this CPU.
Dense inference was still faster. The router did not meet the
predefined loss requirements on both seeds. Keep it optional.

The 44 new parameters bring the full model to 19,930,126.
Each fit used 32,768 training targets and the frozen Sora pilot
with its original recurrent peer and accept-or-keep gate.
See the training records for [1337](../results/route/examples-1337.json)
and [1338](../results/route/examples-1338.json) and the fitted
router records for [1337](../results/route/router-1337.json)
and [1338](../results/route/router-1338.json).

## Transfer to other text

Each entry gives seed 1337 followed by 1338. A negative loss
change means better average next-token predictions than dense.
Net correct counts measure changes to the most likely token.
The development set has 24,576 targets. The [May panel](../results/route/may-panel.json)
has 32,768 targets from 128 separate hosts outside the earlier web check.

| Panel and method | Loss change | Net correct | Mean requested passes |
| --- | ---: | ---: | ---: |
| Development, fixed medium | -0.000166 / -0.000070 | -2 / +26 | 2 / 2 |
| Development, fixed xhigh | +0.000513 / -0.000071 | +4 / +4 | 8 / 8 |
| Development, routed xhigh | -0.000124 / -0.000294 | +2 / +7 | 1.035 / 0.432 |
| Development, no cost penalty | -0.000078 / -0.000609 | 0 / +7 | 2.310 / 2.925 |
| May, fixed medium | -0.000086 / +0.000014 | -17 / -10 | 2 / 2 |
| May, fixed xhigh | -0.000004 / +0.000150 | -27 / -8 | 8 / 8 |
| May, routed xhigh | -0.000169 / +0.000086 | -18 / -6 | 0.964 / 0.444 |
| May, no cost penalty | -0.000316 / +0.000039 | -17 / -14 | 2.135 / 3.106 |

Routed xhigh lost narrowly to medium on development loss for
seed 1337. On May text the router fixed 8 / 35 errors and lost
26 / 41 correct predictions. It skipped advice on 53.6% / 77.5%
of May targets. Against a random assignment of the same depth
counts, its loss changed by -0.000154 / +0.000040. The direction
changed across seeds. A smaller compute budget was the clearer
benefit. See [1337](../results/route/evaluation-1337.json) and
[1338](../results/route/evaluation-1338.json) for all ceilings.

## Measured execution

We timed 48 fixed prefixes of 128 tokens each on four CPU threads.
Each entry is the median of four round means in milliseconds per
next-token prediction. There was no KV cache. The hook that counted
peer calls was removed before timing.

| Method | Seed 1337 | Seed 1338 |
| --- | ---: | ---: |
| Dense | 36.57 | 37.26 |
| Fixed medium | 41.84 | 42.10 |
| Fixed xhigh | 54.24 | 54.73 |
| Routed xhigh | 39.64 | 39.06 |

The peer was skipped on 31 / 34 of the 48 prefixes. Actual mean
peer calls were 0.875 / 0.625. All routed logits matched the fixed
method at the measured depth. Time fell by 5.3% / 7.2% relative
to medium and by 26.9% / 28.6% relative to xhigh. Routing still
cost 8.4% / 4.8% over dense. Hardware, prefix lengths and batching
can change these measurements. See the timing records for
[1337](../results/route/benchmark-1337.json) and
[1338](../results/route/benchmark-1338.json).

## Does training on errors fix the accuracy problem?

Use a [third group of May hosts](../results/route/confirm-panel.json)
disjoint from both earlier groups. We removed 25 of the 192
candidates for training phrase overlap. The 128 selected windows
contain 32,768 targets. Only the learning target changed. All
three routing rules still see the same ten draft features and
pay the same cost per pass.

| Rule | Mean passes | Net correct vs dense | Loss change vs dense |
| --- | ---: | ---: | ---: |
| Fixed medium | 2 / 2 | +6 / 0 | +0.000316 / -0.000353 |
| Loss reduction | 0.957 / 0.441 | +3 / -4 | +0.000113 / -0.000130 |
| Error reduction | 0.303 / 1.469 | +2 / +7 | +0.000074 / +0.000083 |
| Joint loss and error | 0.958 / 1.441 | 0 / +8 | +0.000117 / +0.000016 |

The error rule fixed 19 / 61 mistakes and lost 17 / 54 correct
predictions. The net accuracy changes are small. The corresponding
loss increases are within one paired standard error of zero. No
alternative met the requirement of more correct tokens with no
loss increase on both seeds. These two new labels are research
comparisons only. Generation uses the loss-based router.

## Where the peer runs out of options

After scoring, we used the correct labels to count opportunities.
Only 165 / 518 positions had a different most likely token at any
gated depth than the dense draft. Across all four depths, the
existing peer and gate could have corrected at most 51 / 99
errors, or 0.16 / 0.30 percentage points of accuracy with perfect
selection and zero regressions. At 43 / 98 other positions, a bad
choice could have replaced a correct draft. These counts describe
the current gated proposals on this sample. They do not constrain
other peer weights, gates or models.

Neither word prediction nor CPU latency establishes a reasoning
or leaderboard improvement. See the confirmation reports
for [1337](../results/route/confirmation-1337.json) and
[1338](../results/route/confirmation-1338.json).

## What happens before the depth choice?

We rescored the same confirmation rows to separate the peer's
raw proposal from the 25% blend and the final gate. Each count
below includes a position once if any of the four depths could
change it in the indicated direction. No inference rule knows
which positions these are.

| Prediction | Possible fixes | Correct drafts at risk |
| --- | ---: | ---: |
| Peer alone | 964 / 1,175 | 1,471 / 1,754 |
| Always blend 25% | 319 / 389 | 334 / 375 |
| Accept or keep the blend | 51 / 99 | 43 / 98 |

There were 665 / 811 positions where a correct peer proposal
never won after blending. The blend also corrected 20 / 25 errors
that the raw peer could not fix at any depth. The gate removed
268 / 290 possible blend fixes and protected 291 / 277 correct
drafts from every harmful blend across the four depths.

For a practical comparison, hold depth at two passes. Always using
the raw peer lost 366 / 440 net correct tokens. The 25% blend
gained 10 / 13 and the gate gained 6 / 0. The apparent gain from
always blending on this sample is small compared with the hundreds
of changed predictions. See the [first audit](../results/route/stages-1337.json)
and [second audit](../results/route/stages-1338.json).

Keep plain dense as the default. The next useful experiment is to
learn the strength of a specific edit at a fixed depth and measure
how many correct drafts it damages. Increasing the maximum depth
alone does not address the proposals lost during blending.

The [two-pass strength experiment](peer_blend_results.md) tests this idea
on a separate set of May hosts.
