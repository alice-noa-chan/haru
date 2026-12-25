# Does controlling the strength of advice protect correct answers?

Keep dense as the default. The [protected rule](peer_blend.md) failed on
both pilots. It reduced the number of harmful edits compared with the free
rule, but gave up even more successful corrections on the May sample.
Replacing the old gate with the two predictors uses 19,929,644 parameters.

## Results by seed

Each pair gives seed 1337 first and 1338 second. Negative loss changes favor
the experiment over dense. A fix changes a wrong top prediction to the right
one. A loss of a correct answer does the opposite. Each training set has
32,768 targets, development has 24,576 and May has 32,768.

| Sample and choice | NLL change | Fixes | Correct answers lost | Net correct |
| --- | ---: | ---: | ---: | ---: |
| Train, protected | -0.001324 / -0.001158 | 29 / 18 | 20 / 15 | +9 / +3 |
| Development, old gate | -0.000166 / -0.000070 | 18 / 60 | 20 / 34 | -2 / +26 |
| Development, 12.5% | -0.000846 / -0.000013 | 87 / 83 | 85 / 96 | +2 / -13 |
| Development, free | -0.001065 / -0.000229 | 81 / 79 | 80 / 93 | +1 / -14 |
| Development, protected | -0.001028 / -0.000308 | 18 / 8 | 25 / 10 | -7 / -2 |
| Development, locked | -0.001030 / -0.000247 | 0 / 0 | 0 / 0 | 0 / 0 |
| May, old gate | +0.000410 / -0.000192 | 26 / 82 | 28 / 49 | -2 / +33 |
| May, 12.5% | -0.000025 / +0.000038 | 128 / 122 | 103 / 122 | +25 / 0 |
| May, 25% | +0.003294 / +0.003946 | 240 / 249 | 226 / 235 | +14 / +14 |
| May, free | +0.000045 / +0.000056 | 130 / 123 | 103 / 116 | +27 / +7 |
| May, balanced | +0.000027 / +0.000042 | 109 / 73 | 86 / 66 | +23 / +7 |
| May, protected | +0.000118 / +0.000087 | 27 / 13 | 31 / 20 | -4 / -7 |
| May, locked | +0.000113 / +0.000054 | 0 / 0 | 0 / 0 | 0 / 0 |

The protected May loss changes are smaller than their paired standard
errors (0.000372 and 0.000336). Training gains did not transfer reliably.
The locked control gets nearly the same loss change while keeping every
winner. An improvement in probability estimates can coexist with fewer
correct predictions. This experiment does not measure reasoning accuracy
or establish that the dense base has overfit.

The [first report](../results/blend/evaluation-1337.json) and
[second report](../results/blend/evaluation-1338.json) include the fit
and input hashes, source breakdown and strength counts. The old gate and
dense control reproduced the previous development top counts exactly.
Mean NLL differed by at most 0.0000011 with the separate log normalizer
and target logit calculation. Their paired difference agreed within 0.0000001.

## Does the rule memorize its training rows?

For each training size we fit four times, leaving out a different quarter of
the training windows each time. The table pools predictions for windows
excluded from that fit. Each size covers the same 32,768 targets per seed.

| Windows per fit | Protected NLL change | Protected net correct | Free net correct |
| ---: | ---: | ---: | ---: |
| 48 | -0.000873 / -0.000419 | +8 / -3 | +7 / +27 |
| 96 | -0.001117 / -0.000852 | +9 / -13 | +12 / +11 |
| 192 | -0.001148 / -0.001020 | 0 / -4 | +12 / +16 |

The probability gain grew with more data even on held-out training windows.
It stayed close to the full fit's training gain at 192 windows. The number
of correct answers did not follow that trend. This weakens the case for
simple memorization of the fitting rows. It leaves open sensitivity to the
source mix, sample noise and the choice of target for the protection rule.

On May, the protected model beat random placement of the same strengths
by 0.002099 / 0.000061 NLL. The paired standard errors were 0.000231 /
0.000099. It also produced about 17 / 8 fewer correct answers than that
random placement. Avoiding costly probability mistakes and predicting
which edit will correct the winner are separate tasks. See the checks for
[1337](../results/blend/check-1337.json) and [1338](../results/blend/check-1338.json).

## Does changing the source or matching the context solve it?

With 16,384 fitting targets per source group, the pilot-only rule gained
9 / 4 correct answers on May, but its NLL changed by +0.000182 / -0.000024.
The education and June rule gained 5 / lost 2, with NLL changes of
+0.000111 / +0.000407. Neither training source gave consistent gains on
both measures. These exploratory comparisons reuse the May rows.

With both sources combined, the first 128 targets per May window match the
training context range. NLL changed by -0.000046 / +0.000099 and net correct
by -8 / +3. Longer contexts alone do not explain the difference. See the
[1337](../results/blend/transfer-1337.json) and
[1338](../results/blend/transfer-1338.json) source comparisons.

Keep the blend experimental. A useful next test is to train the peer itself
to correct uncertain drafts, using a separate set of sites for the next
decision. Repeatedly adjusting the rejection threshold on May would make
that sample less useful for judging transfer.
