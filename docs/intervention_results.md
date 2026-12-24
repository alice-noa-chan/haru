# When should Sora accept a second prediction?

Keep dense decoding as the default. A learned decision can prevent most
damage from copying. It rarely turns a wrong answer into a correct one.

We froze two 19,358,528-parameter Sora pilots trained on 100M tokens
each. All new fits and measurements ran locally on CPU. The two columns
below use **the same examples** with independent base seeds. A fix turns
a wrong top prediction into a right one. A regression loses a right one.
Negative changes in mean negative log likelihood (NLL) favor the new path.
See the [protocol and commands](intervention.md) and the raw reports for
[1337](../results/intervention/1337/) and [1338](../results/intervention/1338/).

## Learning when to copy

We trained seven policies for 320 steps each, using both 233 and 997 as
gate seeds on each base. We used 12,288 English targets and 752 practice
questions for fitting, then 6,144 targets and 248 questions for calibration.
The main risk policy weights harmful proposals three times as heavily.
The initial test covered 12,288 English targets and 1,292 individual
synthetic choices. See `gate_233.json` and `gate_997.json` for every arm.

On base 1337 with gate 233, risk raised the clean score from 94 to 143
out of 192. When two people traded objects, it cut the score from 98 to
19. On base 1338 the same comparisons were 98 to 95 and 95 to 97.

We then varied two things independently. We added the mean state of
block five over the prefix and trained with pairs that differ only in
the event. On unseen wording the combined policy got the following
counts in `context.json`. Each column has 192 questions.

| Base / gate | Keep the location | Exchange locations | Ignore a phone call |
| --- | ---: | ---: | ---: |
| 1337 / 233 | 192 | 2 | 98 |
| 1337 / 997 | 192 | 0 | 96 |
| 1338 / 233 | 95 | 94 | 95 |
| 1338 / 997 | 166 | 91 | 95 |

The first base learned a preference for keeping the old location. A
perfect score on that condition alone would hide the failure on trades.

## Fresh English confirmation

We froze the decisions and scored 24,576 targets in 256 new windows.
We also trained a binary gate on the loss change from a quarter-strength
edit. The two weak rows use this objective. See `confirmation.json`.

| Policy | 1337 fixes / regressions | 1338 fixes / regressions | 1337 NLL change | 1338 NLL change |
| --- | ---: | ---: | ---: | ---: |
| Always copy at full strength | 100 / 422 | 106 / 238 | +0.086075 | +0.040214 |
| Risk 233 | 1 / 0 | 0 / 0 | +0.000097 | +0.000047 |
| Risk 997 | 2 / 1 | 3 / 1 | -0.000144 | +0.000106 |
| Weak 233 | 19 / 13 | 4 / 3 | -0.000660 | -0.000206 |
| Weak 997 | 23 / 17 | 8 / 9 | -0.000433 | -0.000724 |

Risk 233 accepted only 114 and 70 proposals. The weak gate lowered loss
in all four fits. Its window-level standard errors ranged from 0.000122
to 0.000343. The largest net top-1 gain was six tokens.

Even with the correct answer available after scoring, the best choice
among quarter, half and full copy could recover only 104 of 15,839 and
110 of 16,039 dense errors. That is under 0.7% on both bases. This limit
applies to the frozen reader and these strengths.

## Public development questions

We used 160 validation questions per task from ARC-Easy, ARC-Challenge,
PIQA and HellaSwag. We summed correct answers across the four tasks.
We used character-normalized scores and never fit a gate on the questions.
The earlier pilot already evaluated the PIQA and HellaSwag validation
splits. These repeated checks cannot establish a leaderboard rank.

| Policy | 1337 out of 640 | 1338 out of 640 |
| --- | ---: | ---: |
| Dense | 221 | 229 |
| Always copy | 216 | 226 |
| Previous confidence rule | 222 | 229 |
| Risk 233 | 220 | 230 |
| Risk 997 | 221 | 229 |
| Learned strength, either seed | 221 | 229 |
| Combined 233 | 222 | 229 |
| Combined 997 | 221 | 230 |

See `context_public.json` for all 25 paths, including changes from one
wrong option to another. No learned copy policy improved both bases here.
