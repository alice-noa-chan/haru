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

## Choosing how many times to review

The hybrid model has 19,600,513 parameters. Adding the 12,452-parameter
depth policy gives 19,612,965. We trained two policies for 240 updates
each. One predicts which depth wins. The other predicts the gain at each
depth. Each can pay a penalty per pass set on calibration data.

| Path | Correct on 12,288 targets, 1337 / 1338 | Mean passes requested, 1337 / 1338 |
| --- | ---: | ---: |
| None | 4,365 / 4,268 | 0 / 0 |
| Low | 4,369 / 4,269 | 1 / 1 |
| Medium | 4,370 / 4,270 | 2 / 2 |
| High | 4,371 / 4,267 | 4 / 4 |
| Extra high | 4,370 / 4,264 | 8 / 8 |
| Predicted winner | 4,365 / 4,269 | 4.12 / 2.44 |
| Predicted gain | 4,366 / 4,270 | 2.81 / 3.07 |
| Predicted gain with penalty | 4,366 / 4,268 | 1.96 / 0.00 |

The gain policy reduced NLL by 0.000160 and 0.000181. Every batch still
ran eight passes because some positions requested all eight. Earlier
states remained visible to later tokens. With a hard cap of two, the
gain policy, one fixed pass and two fixed passes all scored 221 and 229
on the 640 public questions. None fixed or lost a correct answer.
See `depth.json` and `depth_public.json`.

### Measured cost

We timed 27 prefixes of 96 tokens on three CPU threads. Dense median
latency was 33.40 and 34.24 ms. Each entry below is the median of ratios
paired by prefix. The measurements include the last-token projection.
See `timing.json` for all nine paths. These timings concern CPU prefill
and do not estimate GPU throughput or cached generation speed.

| Path | 1337 relative to dense | 1338 relative to dense |
| --- | ---: | ---: |
| Risk gate | 1.014× | 1.048× |
| Combined gate | 1.045× | 1.053× |
| Two fixed passes | 1.323× | 1.262× |
| Routed, cap two | 1.305× | 1.260× |
| Eight fixed passes | 2.119× | 2.134× |
| Routed, cap eight | 2.131× | 2.121× |

The depth selector did not consistently save time at the same cap.
A low average requested depth can hide expensive full-window execution.

## Letting the reviewer suggest any token

We trained two rank-64 projections for 128 updates each on a separate
24,576 English targets per base. Both used the shared vocabulary of
8,192 tokens. Each adds 49,152 parameters. One reviewer plus one
12,993-parameter gate brings the model to 19,420,673 parameters.

The next 24,576 validation targets gave the following results in
`vocab.json`. Counts show how many more or fewer top predictions were
correct compared with dense on these same windows.

| Change | 1337 NLL change | 1338 NLL change | Net correct, 1337 / 1338 |
| --- | ---: | ---: | ---: |
| Block five, quarter | -0.000236 | -0.000127 | -3 / +4 |
| Block five, full | +0.000704 | +0.000887 | -19 / +21 |
| Final block, quarter | -0.000510 | -0.000646 | 0 / +12 |
| Final block, learned quarter | -0.000507 | -0.000646 | +2 / +12 |
| Final block, full | +0.000905 | +0.000602 | -22 / -12 |

With hindsight, the final block could recover 142 and 157 dense errors
at some strength, compared with 67 and 62 for copying. Of those final
block recoveries, 95 and 93 involved answers absent from the prefix.
Copying recovered zero such answers. The new reader expanded the set of
possible fixes. The learned quarter gate accepted 22,652 and 24,576 edits,
giving nearly the same loss as applying every quarter edit.

### Replication with unchanged weights

The fixed block-five quarter edit gained one HellaSwag answer on each
base in the first 640 questions. We selected this path before drawing
128 more questions per task. The 512 new rows exclude every row in
the first comparison. The two bases still share the same questions.
See `vocab_public.json` and `replication.json` for results by task.

| Path | First 640, 1337 / 1338 | Separate 512, 1337 / 1338 |
| --- | ---: | ---: |
| Dense | 221 / 229 | 167 / 167 |
| Block five, quarter | 222 / 230 | 169 / 165 |
| Block five, learned quarter | 222 / 230 | 167 / 165 |
| Final block, quarter | 222 / 228 | 168 / 165 |
| Weak copy, either gate seed | 221 / 230 | 167 / 167 |

On the separate sample the selected path fixed two answers and lost none
on 1337. On 1338 it fixed one and lost three. The improvement did not
repeat across both bases. These small trials support keeping review
optional. They leave open how a jointly trained reviewer would behave
with more training data.

The [joint training follow-up](joint_results.md) tests two starting
points with the whole dense model free to learn.
