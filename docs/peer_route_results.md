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
