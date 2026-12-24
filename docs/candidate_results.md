# Can a small reviewer improve Sora's top 16 guesses?

The [candidate review experiment](candidate_review.md) uses two
frozen Sora checkpoints trained on 100M tokens each. One reviewer
adds 433 parameters for changing scores and 817 for predicting errors.
Together with the dense model this gives **19,359,778 parameters**.
The primary reviewer combines near and distant occurrences with
scores from blocks 4, 7 and 10. It allows a change when its estimate
of the draft's error probability exceeds 50%.

## Next-token prediction

Each cell gives seed 1337 followed by 1338. All six reviewers learned
from 32,768 targets per seed. The two runs used the same 128 validation
windows with 16,384 targets. The dense models got 5,805 / 5,774 right
and had mean negative log likelihood (NLL) of 3.460081 / 3.480973.
The true token was outside the shortlist 4,756 / 4,841 times. These
positions count in all totals and the reviewer cannot change their
loss. See [1337](../results/candidates/english-1337.json) and
[1338](../results/candidates/english-1338.json).

Negative changes in NLL and positive changes in correct counts are
better. All differences below are relative to the same dense checkpoint.

| Information | Guarded NLL change | Guarded net correct | Always edit NLL change | Always edit net correct |
| --- | ---: | ---: | ---: | ---: |
| Draft only | -0.000185 / -0.000124 | 0 / 0 | -0.001559 / -0.000938 | 0 / 0 |
| Last 16 tokens | -0.000234 / -0.000198 | +2 / -6 | -0.001456 / -0.000904 | +2 / -4 |
| Earlier tokens | -0.001479 / -0.001464 | +7 / -1 | -0.002848 / -0.002287 | +10 / -1 |
| Both ranges | -0.001563 / -0.001842 | +8 / +6 | -0.002904 / -0.002626 | +9 / +5 |
| Earlier layers | -0.000067 / -0.000402 | +3 / +1 | -0.001388 / -0.001261 | +3 / +2 |
| Combined | -0.001643 / -0.002135 | +4 / +10 | -0.002829 / -0.002953 | +6 / +11 |

The guarded combined head lowered loss in 70 / 86 of 128 windows.
The paired standard errors were 0.000468 / 0.000495. Most of the
improvement over the guarded draft control was already present with
both distance ranges. Adding earlier layers to those ranges changed
the number correct by -4 / +4.

## Where did those gains come from?

| Target in the visible prefix | Targets | Guarded fixes | New errors | NLL change |
| --- | ---: | ---: | ---: | ---: |
| Yes | 5,076 | 66 / 45 | 29 / 22 | -0.021684 / -0.009656 |
| No | 11,308 | 14 / 19 | 47 / 32 | +0.007353 / +0.001241 |

The combined head changed 568 / 430 top choices. It gained 37 / 23
correct predictions on repeated tokens and lost 33 / 13 on first
occurrences. A first occurrence means the token is missing from this
window's visible prefix. It can still be a familiar word or word part.

## Did predicting errors make edits safer?

The combined error predictor's mean squared probability error (Brier
score) was 0.160755 / 0.159811. A constant prediction using the
training error rate scored 0.228831 / 0.228238. Lower is better.
The draft-only predictor scored 0.160487 / 0.159716. The extra
information did little for error prediction.

The guard permitted edits at 12,278 / 12,407 positions, including
2,770 / 2,773 where the draft was already correct. Compared with
always applying the combined edit, the guard prevented three new
errors on each seed. It also blocked five / four successful fixes.
The error label tells the reviewer when the draft is likely wrong.
It does not tell the reviewer whether a specific change will help.

## Transfer to 512 public validation questions

We checked the source file hashes, answer token counts and dense
scores against the earlier [context experiment](context_results.md).
Each task contributed 128 questions. We divided each option's summed
log probability by its character count. See [1337](../results/candidates/public-1337.json)
and [1338](../results/candidates/public-1338.json).

| Task | Dense correct | Guarded combined correct | Unguarded split correct |
| --- | ---: | ---: | ---: |
| ARC-Easy | 35 / 39 | 34 / 39 | 35 / 39 |
| PIQA | 65 / 66 | 63 / 66 | 64 / 66 |
| ARC-Challenge | 32 / 25 | 32 / 26 | 32 / 26 |
| HellaSwag | 35 / 37 | 37 / 35 | 37 / 37 |
| All 512 | 167 / 167 | 166 / 166 | 168 / 168 |

The guarded combined head corrected two answers and lost three
on each seed. It changed 7 / 5 answers in total, including changes
from one wrong answer to another. Without the guard the same head
scored 167 / 168. The unguarded split head corrected 2 / 4 and lost
1 / 3. A single extra answer after comparing six reviewers and
two policies is weak evidence. We picked this setting for a repeat.

## Free generation

Each model produced 256 tokens across 16 fixed prompts. We verified
that the dense counts on each prompt matched the earlier peer run.
There were 208 four-token spans per run. We counted each occurrence
after the first within its own generated continuation.

| Model | Continuations changed | Repeated spans |
| --- | ---: | ---: |
| Dense | 0 / 0 | 6 / 0 |
| Guarded draft control | 0 / 0 | 6 / 0 |
| Guarded combined | 3 / 10 | 4 / 3 |
| Unguarded combined | 4 / 10 | 4 / 3 |

One prompt per seed accounts for the entire change in repetition.
The direction reversed between seeds. This small check does not
establish a generation quality gain. See the counts for
[1337](../results/candidates/generation-1337.json) and
[1338](../results/candidates/generation-1338.json).

## Protecting first occurrences on another 16,384 targets

We kept the combined head fixed. The new sample contained 5,003
targets seen in the visible prefix and 11,381 first occurrences.
The dense models got 5,584 / 5,535 tokens right. The shared policy
can move probability between the two groups. The grouped policy
can redistribute probability only within each group. All changes
below are against dense on this second sample.

| Policy | Overall NLL change | First occurrence NLL change | Net correct on first occurrences | Net correct overall |
| --- | ---: | ---: | ---: | ---: |
| Shared, guarded | -0.002119 / -0.001666 | +0.007086 / +0.001585 | -11 / +5 | +17 / +17 |
| Grouped, guarded | -0.001067 / -0.001139 | -0.000110 / -0.000553 | +7 / +15 | +1 / +12 |
| Shared, always | -0.003492 / -0.002311 | +0.005929 / -0.000274 | -12 / +6 | +18 / +19 |
| Grouped, always | -0.002140 / -0.001701 | -0.001187 / -0.001132 | +7 / +16 | +1 / +12 |

Grouping met the narrow goal. With the guard enabled, first
occurrence losses fell on both seeds and overall NLL stayed below
dense. New errors on first occurrences fell from 26 / 23 to 4 / 13.
The tradeoff was substantial. On repeated tokens the guarded policy
went from gaining 28 / 12 correct predictions to losing 6 / 3.
The unguarded grouped version also lowered mean NLL in both groups
on both seeds. See [1337](../results/candidates/groups-1337.json)
and [1338](../results/candidates/groups-1338.json).

## Repeat on the other 640 questions

We fixed the unguarded split head before scoring these questions.
Each task supplied another 160 rows. We checked the actual row
indices for all four tasks. None overlapped the first 512. Both
samples had been used in earlier Sora experiments. The dense counts
match the [peer replication](peer_results.md). See the new reports
for [1337](../results/candidates/replication-1337.json) and
[1338](../results/candidates/replication-1338.json).

| Policy | Correct out of 640 | Fixes | New errors |
| --- | ---: | ---: | ---: |
| Dense | 221 / 229 | 0 / 0 | 0 / 0 |
| Split, always | 221 / 228 | 2 / 1 | 2 / 2 |
| Split, guarded | 220 / 227 | 1 / 1 | 2 / 3 |
| Combined, always | 219 / 229 | 0 / 2 | 2 / 2 |
| Combined, guarded | 218 / 228 | 0 / 1 | 3 / 2 |
| Grouped, always | 222 / 229 | 3 / 2 | 2 / 2 |
| Grouped, guarded | 221 / 229 | 1 / 1 | 1 / 1 |

The one-answer gain for the split head did not repeat. The grouped
head was an exploratory comparison on these questions. One extra
answer on one seed and a tie on the other cannot establish a gain.

## Decision

Keep the 19,358,528-parameter dense model as the default. The
candidate reviewer can improve mean token loss, but none of these
comparisons shows a reliable improvement on public questions.
This sample cannot give a leaderboard rank. For a follow-up, train a
decision on the change in loss from a proposed edit using independent
training examples. Compare it with always accepting that same edit.
This would directly test whether the proposed change helps.
