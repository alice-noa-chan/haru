# When is a second look useful?

The [value experiment](value_review.md) holds the 100M-token Sora
pilots and their combined candidate heads fixed. Four rules add 104
parameters for a total of **19,359,882**. They estimate the benefit
of accepting a proposal now and asking for another pass. The extra
passes reuse the small head. There is one pass through the dense
decoder at every effort.

## Do the rules beat the same edit applied everywhere?

We fit each set of rules on 65,536 independent training targets.
There were two validation slices of 16,384 targets each. The primary
comparison was low effort against always applying the same edit.
We required lower negative log likelihood (NLL) in all four cells.
Lower is better. These numbers give the change from always editing.

| Seed | Slice | Low | Medium | High | Xhigh |
| --- | --- | ---: | ---: | ---: | ---: |
| 1337 | First | +0.000242 | -0.000165 | -0.000285 | -0.000294 |
| 1337 | Repeat | +0.000104 | -0.000273 | -0.000531 | -0.000735 |
| 1338 | First | -0.000163 | -0.000505 | -0.000472 | -0.000423 |
| 1338 | Repeat | -0.000118 | -0.000502 | -0.000714 | -0.000712 |

The one-pass decision missed the target on both slices of seed 1337.
It still beat the earlier error guard in all four cells. Allowing a
second pass lowered mean loss in every cell relative to both low and
always editing. The paired standard errors for medium versus always
were 0.000216, 0.000219, 0.000242 and 0.000221 in table order. The
first two differences were small relative to this uncertainty.

## How do the policies compare with dense?

Each cell gives seed 1337 followed by 1338, combining both slices
for 32,768 predictions per seed. The dense models got 11,311 / 11,166
right. See [1337](../results/value/trial-1337.json) and
[1338](../results/value/trial-1338.json) for the full comparisons.
The score multiplier uses the same training examples and preserves
the order of the 16 candidates. Its fitted values were 0.9524 / 0.9518.

| Policy | NLL change | Net correct | Net correct on first occurrences | Mean head passes |
| --- | ---: | ---: | ---: | ---: |
| Score multiplier | -0.000797 / -0.000751 | 0 / 0 | 0 / 0 | 0 |
| Always edit once | -0.003242 / -0.002187 | +50 / -11 | -33 / -11 | 1 |
| Original error guard | -0.001788 / -0.001220 | +50 / -9 | -34 / -10 | 1 |
| Fixed two | -0.003381 / -0.002013 | +34 / -19 | -64 / -23 | 2 |
| Fixed four | -0.002387 / -0.000888 | +45 / -26 | -99 / -39 | 4 |
| Fixed eight | +0.000187 / +0.001336 | +24 / -29 | -151 / -43 | 8 |
| Low | -0.003069 / -0.002328 | +29 / 0 | -21 / -19 | 1 |
| Medium | -0.003461 / -0.002690 | +30 / -2 | -22 / -29 | 1.52 / 1.62 |
| High | -0.003650 / -0.002780 | +34 / -4 | -23 / -38 | 2.14 / 2.43 |
| Xhigh | -0.003757 / -0.002754 | +32 / 0 | -26 / -37 | 2.96 / 3.42 |

Eight unconditional edits made mean loss worse on both seeds.
Adaptive review avoided that failure. Every effort still lost correct
predictions on tokens absent from the visible prefix. Increasing the
limit did not reliably improve the number of correct predictions.

## Is the choice of positions useful?

We compared medium with low and with a random second pass. The
random control selects exactly as many positions in each window as
the rule. Both are allowed to keep the better predicted edit. We
calculated the exact expectation over random subsets. These results
are changes in NLL per target relative to low effort.

| Seed | Slice | Positions chosen | Learned | Random | Learned minus random | Paired standard error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1337 | First | 8,567 | -0.000408 | -0.000242 | -0.000166 | 0.000079 |
| 1337 | Repeat | 8,520 | -0.000376 | -0.000283 | -0.000093 | 0.000077 |
| 1338 | First | 10,173 | -0.000341 | -0.000229 | -0.000112 | 0.000063 |
| 1338 | Repeat | 10,162 | -0.000384 | -0.000276 | -0.000108 | 0.000060 |

The observed advantage was small and consistent at two passes.
The extra stage changed net correct counts by +1, 0, -2 and 0
relative to low. At four and eight passes the loss advantage over
random selection changed sign across slices. See the routing checks
for [1337](../results/value/routing-1337.json) and
[1338](../results/value/routing-1338.json). The pass counts do not
measure runtime savings.

## Did review improve question answering?

We used the same four tasks, row selections and character-normalized
option scores as the [candidate study](candidate_results.md). Source
hashes, token counts, dense results, the one-pass edit and the error
guard matched the old records. Each column shows correct answers on
seed 1337 followed by seed 1338. These validation rows have been used
in previous studies.

| Policy | First 512 | Other 640 | Total out of 1,152 |
| --- | ---: | ---: | ---: |
| Dense | 167 / 167 | 221 / 229 | 388 / 396 |
| Score multiplier | 168 / 165 | 222 / 227 | 390 / 392 |
| Always edit once | 167 / 168 | 219 / 229 | 386 / 397 |
| Error guard | 166 / 166 | 218 / 228 | 384 / 394 |
| Fixed two | 167 / 167 | 219 / 229 | 386 / 396 |
| Fixed four | 167 / 167 | 220 / 228 | 387 / 395 |
| Fixed eight | 164 / 168 | 217 / 227 | 381 / 395 |
| Low | 166 / 168 | 218 / 229 | 384 / 397 |
| Medium | 167 / 167 | 218 / 229 | 385 / 396 |
| High | 167 / 167 | 219 / 227 | 386 / 394 |
| Xhigh | 167 / 167 | 219 / 227 | 386 / 394 |

On the first 512 questions medium fixed three answers and lost three
on each seed. On the other 640 it fixed none and lost three on 1337.
It fixed two and lost two on 1338. Its improvement in average token
loss did not carry over to answer accuracy. See the first sample for
[1337](../results/value/public-1337.json) and
[1338](../results/value/public-1338.json), and the other sample for
[1337](../results/value/replication-1337.json) and
[1338](../results/value/replication-1338.json).

## Greedy continuation check

We verified that the prompt row hashes and the dense results for
every prompt matched the previous candidate comparison. Each policy
generated 256 tokens over 16 prompts, giving 208 four-token spans.
The counts below exclude the prompt itself.

| Effort | Continuations changed from dense | Repeated spans |
| --- | ---: | ---: |
| None | 0 / 0 | 6 / 0 |
| Low | 3 / 7 | 4 / 0 |
| Medium | 6 / 9 | 4 / 3 |
| High | 7 / 11 | 7 / 3 |
| Xhigh | 7 / 11 | 7 / 3 |

A single prompt accounts for each nonzero change in repetition.
The direction of the medium result differed by seed. See the
per-prompt counts for [1337](../results/value/generation-1337.json)
and [1338](../results/value/generation-1338.json).

## Decision

Keep dense as the default. Keep medium as an optional research
setting for the next comparison. It used fewer than two head passes
on average and had a small loss advantage over randomly assigned
extra passes. The four- and eight-pass limits did not consistently
improve that advantage. These results do not establish improved
reasoning or a leaderboard rank.

The main limitation is the candidate set. The reviewer cannot add
a missing answer to the 16 guesses. A useful next test is to measure
how often a better answer is available from an earlier block but
absent from the final shortlist. Check this before training a larger
reviewer or increasing the number of passes.
