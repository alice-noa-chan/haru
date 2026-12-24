# Check for overfitting before longer training

Use the same windows at each checkpoint. Replay the original training
shuffle and separate windows seen before step 5,120, windows first
used later and the 96 windows used in a separate AdamW continuation.
For the pilot validation sample, skip all 1,024 windows used in the
original monitoring curve. For each extra source, use one first
window per selected validation host. Exclude the 64 June hosts in
the [lighter loss test](auxiliary_results.md).

```sh
python -m haru.generalization --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --control runs/joint-continue-1337 --data runs/haru4-data/clean --recent runs/recent-2026-25 --education runs/education-extra --output runs/gap-1337.json
```

Repeat with 1338 in every path and add
`--late runs/haru4-data/checkpoints/eleven-muon-1338/step6080.pt`.
Only that seed has a saved model at step 6,080. Use the original
`resume.pt` from step 5,120. The command never updates weights.

Every delta is the named checkpoint's loss minus the final pilot's
loss on the same windows. A positive delta for step 5,120 means the
pilot improved by the end. A positive delta for the later dense
continuation means it got worse. Compare changes within each source.
Different sources can have very different baseline difficulty.
Paired standard errors use windows as the unit and do not account
for every possible dependency between documents.

## Track later pilots

Add `--checkpoint-every 320 --monitor-train-rows 128 --eval-rows 1024`
to a pilot long enough to reach several checks. The first check
must come after at least 128 training windows. Choose the sample
size before starting and keep it unchanged on resume. The default
of zero disables this feature.

At each check, including the final update, the trainer measures
ordinary next-token loss on the same first shuffled training rows.
It records validation loss minus training loss as `gap`. Watch for
a falling training loss with rising validation loss across several
checks. A single increase or a positive gap alone is inconclusive.
The training sample is fixed, so it mostly measures retention of
early examples. Check fresh sources as well.

The trainer keeps the lowest validation loss after an update.
Ties keep the earlier weights. The best weights travel inside
`resume.pt` and are written to `best.pt` at completion. This needs
one extra CPU copy of the weights and increases checkpoint size.
The last update stays in `model.pt`. The report identifies the
best update. Training still runs for the requested number of steps.
Use a separate, untouched test set after choosing the checkpoint.

## What the two pilots show

The original 1,024 validation windows gave these mean next-token
losses. Lower values are better. The 6,080 to 6,104 movement had
opposite signs on the two seeds.

| Seed | 5,120 | 5,440 | 5,760 | 6,080 | 6,104 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1337 | 3.459748 | 3.448324 | 3.435771 | 3.420208 | 3.421679 |
| 1338 | 3.467064 | 3.456613 | 3.445080 | 3.435660 | 3.434455 |

We rescored the saved weights on CPU with 128 windows per group
and 96 for the continuation. Each window has 256 targets. The
training samples differ by seed because the pilots shuffled their
data differently. Both seeds use the same validation windows.
We checked all late and continuation windows for exact earlier
exposure under the corresponding shuffle. No matches were found.

The table reports **later loss minus earlier loss**. Negative
numbers mean improvement. The first pair of columns reverses
the sign of the raw `step5120` delta in the JSON files. The last
two columns compare the separate 48-step AdamW run with its own
starting pilot. This run used two windows per update and a fresh
optimizer. It cannot predict the effect of resuming the original
Muon and AdamW schedule.

| Window group | 5,120 to 6,104, seed 1337 | Seed 1338 | Extra 48, seed 1337 | Seed 1338 |
| --- | ---: | ---: | ---: | ---: |
| Seen by 5,120 | +0.010920 | +0.005602 | -0.001556 | -0.001807 |
| First seen after 5,120 | -0.235773 | -0.232499 | -0.000818 | -0.002803 |
| Used in the extra 48 steps | -0.036213 | -0.042681 | -0.165980 | -0.165880 |
| Pilot validation | -0.032891 | -0.025174 | -0.002702 | -0.001839 |
| June web validation | -0.032897 | -0.054502 | +0.000230 | -0.000718 |
| Education validation | -0.022040 | -0.043313 | -0.002719 | +0.000037 |

All three validation sources improved from step 5,120 to the end
on both seeds. The gain on newly seen training rows was much larger.
The early training rows lost a little ground. Their changes were
within two paired standard errors of zero on each seed.

The extra 48 steps improved all 96 fitted windows on each seed.
The improvement on pilot validation was much smaller. Both June
changes were smaller than one paired standard error. Education
improved on one seed and stayed nearly flat on the other. This
is evidence of fitting specific examples with limited transfer.
It does not establish verbatim memorization or a sustained increase
in validation loss.

Keep the dense pilot as the reference. Prefer fresh, filtered
windows for the next comparison and avoid repeating this small
batch. Track training and validation together. Check several
successive points and compare the best checkpoint on fresh
sources before extending the run. Reserve separate final data
because these samples now inform development decisions.

The [seed 1337](../results/generalization/gap-1337.json) and
[seed 1338](../results/generalization/gap-1338.json) reports include
checkpoint hashes, the validation curve, row hashes and paired
standard errors. Only seed 1338 had a saved 6,080-step checkpoint
for rescoring, so we cannot retest the small late rise on seed 1337.
