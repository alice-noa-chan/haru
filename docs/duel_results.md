# What changed when Sora compared its top two guesses directly?

The [pair experiment](duel.md) followed the [width comparison](width_results.md).
All five policies below were evaluated on the same two new English
slices. Each pair network adds 817 parameters. With just this network
the model has **19,359,345 parameters**. Including the wide reviewer
brings it to **19,360,595**.

## Did the pair get more answers right?

The two seeds supplied 29,909 / 29,990 eligible training pairs from
65,536 training targets each. We kept all targets for evaluation.
The main policy sees the draft, context counts, context similarities
and scores from three earlier blocks. It moves probability only
between the original first and second choices.

| Seed | Slice | Dense correct | Pair fixes | Pair new errors | Net correct | NLL change |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1337 | First | 5,657 | 137 | 156 | -19 | -0.000536 |
| 1337 | Repeat | 5,806 | 191 | 165 | +26 | -0.000141 |
| 1338 | First | 5,604 | 128 | 110 | +18 | -0.001206 |
| 1338 | Repeat | 5,733 | 143 | 111 | +32 | -0.000048 |

The pair improved top-choice accuracy in three of four cells.
It missed the planned requirement of improving all four. A small
decrease in negative log likelihood (NLL) on the first slice of
1337 came with 19 fewer correct predictions. See the records for
[1337](../results/width/duel-1337.json) and
[1338](../results/width/duel-1338.json).

## The cost on first occurrences

Each cell gives seed 1337 followed by 1338, combining both slices.
Each seed contributes 32,768 targets. First occurrences are tokens
absent from the visible part of the window. All changes are against
the original dense prediction.

| Policy | Mean NLL change | Net correct | Net correct on first occurrences |
| --- | ---: | ---: | ---: |
| Wide reviewer | -0.003199 / -0.005494 | -13 / +43 | -144 / -25 |
| Pair using draft statistics | -0.000151 / -0.000243 | +27 / +9 | +19 / +8 |
| Pair adding context | -0.000210 / -0.000661 | -4 / +39 | -58 / -17 |
| Pair adding context and layers | -0.000338 / -0.000627 | +7 / +50 | -60 / -11 |
| Pair merged with wide review | -0.003530 / -0.005289 | -4 / +60 | -103 / -20 |

The main pair gained 67 / 61 correct predictions on repeated tokens.
The draft-only version was the only pair control to gain correct
predictions on first occurrences on both seeds. The comparison
between context alone and context plus earlier layers changed net
correct counts by +11 / +11. The layer contribution was smaller
than the changes caused by context, and it did not protect first
occurrences consistently.

## Public questions

We verified that all dense and wide results matched the earlier
width study on these questions. The first sample is recorded for
[1337](../results/width/duel-public-1337.json) and
[1338](../results/width/duel-public-1338.json). See the other
sample for [1337](../results/width/duel-replication-1337.json) and
[1338](../results/width/duel-replication-1338.json).

| Policy | First 512 | Other 640 | Total out of 1,152 |
| --- | ---: | ---: | ---: |
| Dense | 167 / 167 | 221 / 229 | 388 / 396 |
| Wide reviewer | 167 / 162 | 221 / 226 | 388 / 388 |
| Pair using draft statistics | 168 / 164 | 220 / 227 | 388 / 391 |
| Pair adding context | 169 / 165 | 220 / 228 | 389 / 393 |
| Pair adding context and layers | 169 / 165 | 219 / 225 | 388 / 390 |
| Pair merged with wide review | 167 / 160 | 218 / 225 | 385 / 385 |

The main pair fixed 7 / 4 answers and lost 7 / 10. It improved
the first sample on one seed. That gain disappeared on the next
sample. Combining the two reviewers reduced accuracy on both seeds.

## Repetition in greedy continuations

The [generation comparison](duel.md#generate-with-a-fitted-head)
used the same 16 prompts as the earlier studies. The dense counts
and prompt hashes matched for both seeds. Every policy generated
256 tokens with 208 four-token spans. See the per-prompt results
for [1337](../results/width/generation-1337.json) and
[1338](../results/width/generation-1338.json).

| Policy | Continuations changed from dense | Repeated spans |
| --- | ---: | ---: |
| Dense | 0 / 0 | 6 / 0 |
| Combined 16 | 11 / 13 | 7 / 5 |
| Combined 32 | 11 / 13 | 7 / 5 |
| Pair | 4 / 10 | 4 / 7 |
| Merged | 8 / 13 | 4 / 3 |

The pair reduced repetition on one seed and increased it on the
other. At most two prompts per seed changed their repetition count.
Keep dense as the default. The next priority is to improve what
the backbone learns during training. These small post-training
edits have yet to deliver reliable gains on public questions.
The local samples do not provide a leaderboard rank.
