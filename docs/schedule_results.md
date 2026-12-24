# Does a training-only reviewer help Sora?

We kept the 11-block backbone and scored it with the reviewer removed.
See the [protocol and commands](schedule.md) for update counts, data
selection and the checks planned before the follow-up trials.

## First screen

All 20 runs used a T4 with native FP16 and efficient SDPA. Each saw
524,288 targets. Within each seed, all ten first-batch losses matched.
The early switch matched constant review through step 64, and the late
switch matched dense through step 64, on every recorded window.
The dense validation losses were 5.894355 and 5.891299 at step 128.

The table shows the change from dense on 16,384 validation targets.
A negative loss change or a positive token count favors the new path.
The columns for each metric use seeds 1337 and 1338 respectively.

| Training correction | NLL change, 1337 | NLL change, 1338 | Net correct tokens, 1337 / 1338 |
| --- | ---: | ---: | ---: |
| Cosine, primary | +0.000458 | +0.003107 | +8 / -5 |
| Linear | +0.000845 | +0.005995 | +47 / -19 |
| First half only | +0.004404 | +0.000490 | +24 / +12 |
| Second half only | +0.014747 | +0.013850 | +27 / +19 |
| Fixed 12.5% | +0.019628 | +0.024455 | +3 / -20 |
| Fixed 25% | +0.075017 | +0.081003 | +17 / -23 |
| Fixed 50% | +0.223309 | +0.239799 | -61 / -23 |
| Fixed 25%, detached source | +0.072290 | +0.071943 | -58 / +10 |
| Fixed 25%, final block | +0.070117 | +0.073829 | +15 / -29 |

For cosine the paired standard errors were 0.004014 and 0.005892.
Neither seed showed the required 0.01 improvement. At 50% strength the
unedited model lost on all 64 windows in each seed. Keeping the same
total strength while moving the edits from the second half to the first
reduced this penalty. It did not produce a consistent loss advantage.
We did not measure inference with the branch attached in this screen.

The [recorded window losses](../results/schedules/screen.json) include
the three checkpoints, initial losses, hardware, hashes and run settings.
Each directory name is a top-level key. The common settings appear once
per seed. To recover each original report, add its arm name and the
common settings to its corresponding result.

## Changing one training condition

We trained 18 more models. The [raw results](../results/schedules/secondary.json)
give all three checkpoints. The table reports final dense loss, then the
change for each training branch against its own matched control. Seeds
are ordered 1337 then 1338.

| Change | Dense loss | Cosine change | Constant quarter change |
| --- | ---: | ---: | ---: |
| Swap the data orders | 5.895118 / 5.902471 | +0.000737 / -0.000546 | +0.076365 / +0.066964 |
| Halve the base rates | 5.996797 / 5.981758 | +0.003074 / +0.002703 | +0.053745 / +0.056214 |
| Use AdamW alone | 6.157812 / 6.122660 | -0.037606 / +0.010258 | +0.061265 / +0.091552 |

Changing the data order left cosine within 0.001 of its own dense
control. Under AdamW alone, cosine helped only one seed. Changing
the optimizer and data order together would have hidden this difference.
At the same number of targets the original dense Muon recipe had lower
loss than either AdamW-only run. AdamW also took fewer seconds per
update on this T4. That calls for a separate comparison at similar
elapsed time.

## Five times as many training targets

At 2,621,440 training targets we used a different set of 256 validation
windows with 65,536 target tokens. The cosine branch was removed before
all measurements. These are the paired changes from dense at each step.

| Seed | Step 80 | Step 160 | Step 320 | Final paired SE | Net correct tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1337 | +0.026349 | +0.010709 | -0.002468 | 0.002134 | +74 |
| 1338 | +0.016404 | +0.014294 | -0.013079 | 0.002288 | +143 |

The gain appeared only at the final measurement. The first seed missed
the practical cutoff. The second cleared it. This is the first longer
comparison in this study to lower loss on both seeds. See the
[per-window measurements](../results/schedules/longer.json).

| Seed and model | First 640 | Second 512 | Total out of 1,152 | Strict pairs out of 80 |
| --- | ---: | ---: | ---: | ---: |
| 1337 dense | 195 | 160 | 355 | 1 |
| 1337 cosine | 201 | 163 | 364 | 0 |
| 1338 dense | 200 | 158 | 358 | 0 |
| 1338 cosine | 208 | 150 | 358 | 0 |

On seed 1337 the changed answers included 40 fixes and 31 regressions.
On 1338 there were 32 of each. Pooling the first sample alone would
hide eight lost answers in the second sample on 1338. The two samples
are from the [previous development comparison](domain.md). The
[option predictions](../results/schedules/longer_scores.json) are
bound to the exported model hashes. These models started from random
weights and are much earlier in training than the 100M-token pilots.

## Changing the two learning rates

The best short run increased the AdamW rate for the tied embedding and
normalization weights to 0.0012. The hidden matrices kept Muon at 0.01.
All four combinations trained for 128 updates on the original screen
rows. See the [additional runs](../results/schedules/rates.json) and
[original controls](../results/schedules/screen.json).

| AdamW rate | Muon rate | NLL, 1337 / 1338 | Correct, 1337 / 1338 | Seconds, 1337 / 1338 |
| ---: | ---: | ---: | ---: | ---: |
| 0.0008 | 0.010 | 5.894355 / 5.891299 | 2,168 / 2,143 | 21.88 / 22.09 |
| 0.0012 | 0.010 | 5.834747 / 5.817915 | 2,176 / 2,204 | 21.85 / 22.29 |
| 0.0008 | 0.015 | 5.955558 / 5.949798 | 2,136 / 2,083 | 22.36 / 22.39 |
| 0.0012 | 0.015 | 5.880314 / 5.870895 | 2,131 / 2,138 | 22.30 / 22.18 |

Raising only the AdamW rate reduced loss by 0.059608 and 0.073385.
The paired standard errors were 0.006304 and 0.007051. Increasing only
the Muon rate raised loss by 0.061204 and 0.058499.

With AdamW alone at 0.0008, 224 updates consumed 917,504 targets in
21.25 and 21.37 seconds. Loss was 5.850184 and 5.836866. Top-1 counts
were 2,083 and 2,097. This was a better loss than the original Muon
control in similar time but required 75% more data. The higher AdamW
rate combined with Muon still had the lowest loss at this duration.
These times include the three evaluations and exclude setup and saving.

## Restart verification

In the [T4 restart test](../results/schedules/restart.json), the original
named Sora pilot completed eight updates on 131,072 targets. A second
run stopped at four updates and resumed in a fresh process. All 90 model
tensors matched exactly. Both runs ended with validation NLL 7.756500.
This checks the existing pilot's resume path with FP16 and both optimizers.

## Higher rate on longer runs

We raised only the AdamW rate to 0.0012 in the 320-update, 32-row runs.
The [matched checkpoints and scores](../results/schedules/ratecheck.json)
include all 256 window losses. Each pair used the same first batch,
initial loss, validation indices and training order.

| Seed | Dense at 0.0008 | Dense at 0.0012 | NLL change | Paired SE | Windows improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1337 | 4.979183 | 4.923214 | -0.055969 | 0.003102 | 219 / 256 |
| 1338 | 4.980731 | 4.913602 | -0.067129 | 0.002892 | 239 / 256 |

The same direction held at steps 80 and 160. By step 320 the new rate
also gained 59 and 193 correct tokens. The loss reduction was smaller
than at the first checkpoint, so the size of the early advantage should
not be extrapolated to a long run.

| Seed | 640 questions at 0.0008 / 0.0012 | 512 questions at 0.0008 / 0.0012 | Fixes / regressions |
| --- | ---: | ---: | ---: |
| 1337 | 195 / 202 | 160 / 167 | 45 / 31 |
| 1338 | 200 / 209 | 158 / 163 | 44 / 30 |

Each seed gained 14 correct answers across the two samples. Exact
two-sided paired binomial tests give p = 0.135 and 0.130. These small
changes are uncertain. Both models at 0.0012 solved only one of the
80 strict pairs. We selected the rate for its lower English loss.

### Independent rows and token frequencies

We downloaded all six dense exports, checked their SHA-256 digests and
loaded each model on CPU. We used FP32 to score 128 additional windows.
Each cell gives the change relative to 0.0008 with no training branch.
See [the per-window counts and losses](../results/schedules/frequency.json).

| Frequency rank | Targets | Cosine 1337 / 1338 | Higher AdamW rate 1337 / 1338 |
| --- | ---: | ---: | ---: |
| 1–512 | 20,607 | +0.001451 / -0.012527 | -0.022296 / -0.037645 |
| 513–2,048 | 6,193 | -0.015741 / +0.001845 | -0.097058 / -0.105209 |
| 2,049–8,192 | 5,968 | -0.018395 / -0.016052 | -0.161032 / -0.149284 |
| All | 32,768 | -0.005413 / -0.010453 | -0.061694 / -0.070747 |

The larger AdamW rate improved all three groups on both seeds. The
largest reduction per token came from the least frequent group. It
also gained 108 and 121 correct tokens across these windows. Cosine
lost 20 correct tokens on the first seed and gained 62 on the second.

## Independent seed for the cosine branch

The [third seed](../results/schedules/held.json) used the next 256
validation windows. The change in unedited NLL was +0.037476 after 80
updates, +0.013874 after 160 and -0.003441 after 320. The final paired
standard error was 0.002451. Dense and cosine finished at 4.982584 and
4.979143, with 12,249 and 12,265 correct tokens respectively.

On the first development sample cosine gained two answers, and on the
second it gained one. Across both it fixed 32 answers and lost 29.
Neither model solved a strict pair. In all three longer trials cosine
reduced loss at the final measurement. Only one reduction reached 0.01.
Keep the training branch optional and prioritize the rate change.

## Original batch size and validation sample

Each new run used 320 updates of 64 rows for 5,242,880 targets.
The [pilot reports and predictions](../results/schedules/pilot_rate.json)
include the old step-320 losses and the new checkpoint hashes. On each
seed we reproduced the old initial validation loss exactly. We verified
the data hashes, tokenizer, optimizer settings apart from the AdamW
rate, warmup and first 20,480 row IDs. Both evaluations used the first
1,024 validation rows, or 262,144 targets.

| Seed | Historical NLL at 0.0008 | New NLL at 0.0012 | Change | New targets per second |
| --- | ---: | ---: | ---: | ---: |
| 1337 | 4.651918 | 4.586187 | -0.065731 | 38,621 |
| 1338 | 4.669504 | 4.602933 | -0.066571 | 38,504 |

The higher rate cleared the 0.01 threshold again. These controls come
from saved histories of the original 100M-token pilots. We have no
per-window baseline losses or public predictions at that step.

The new models scored 204 and 206 out of 640, then 160 and 156 out
of 512. Neither solved a strict pair out of 80. Both totals were lower
than the earlier 32-row higher-rate runs. Both used 40 warmup updates.
Doubling the batch size doubled the training targets and the number
of targets seen during warmup. The validation samples also differed.
The matched loss comparison supports a longer test of the higher rate. It gives
no assurance of better reasoning or a higher leaderboard score.
