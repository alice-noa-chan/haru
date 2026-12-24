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
