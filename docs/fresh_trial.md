# How much new English text should replace the pilot mix?

Start each run from the same 100M-token Sora checkpoint for its seed.
The [original continuation](joint_results.md) used 96 windows from
the original sources that the pilot had skipped. Its dense weights
are the control. No run replays the pilot's fitted rows.

| Run | Pilot source | Extra FineWeb-Edu | June 2026 web |
| --- | ---: | ---: | ---: |
| Dense control | 96 | 0 | 0 |
| Half | 48 | 43 | 5 |
| Fresh | 0 | 86 | 10 |

We read the two [additional sources](extra_data.md) separately.
Use their pinned manifest hashes and verify every input file.
The half mix keeps the first pilot window of each update and
replaces the second. The fresh mix keeps these replacements and
changes the first window too. Draw without replacement within
each source and seed. The same seed always gives the same rows.

Set `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4`. Repeat with
1338 in every path. Keep the existing 48 AdamW updates, batch
size two, eight warmup steps, peak rate 0.00005, weight decay
0.01 and 24,576 prediction targets. The inference graph stays
unchanged. These are short CPU experiments.

```sh
python -m haru.fresh_trial --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --control runs/joint-continue-1337 --data runs/haru4-data/clean --education runs/education-extra --recent runs/recent-2026-25 --output runs/fresh-1337
```

Compare each mix with the matched dense control on pilot, education
and June validation windows. Use equal source weights. Require a mean
loss reduction of at least 0.001 on each seed with no source worse
by more than 0.002 on either seed before recommending a change.
Report training fit separately. Keep public questions out of this
selection rule.

## Evaluate the mixes

Run the same command with `haru.fresh_eval` as the module. It reads
the saved control and both new models. Check the original pilot
and each extra source separately. Use 64 validation windows per
source, with one per host for the new sources. Exclude the first
1,024 pilot monitor rows, the first 8,000 rows of the earlier
seed-671 validation shuffle and the [checkpoint study](generalization.md)
samples. Also skip the earlier 64 June hosts from the light auxiliary
loss study. These development rows cannot serve as a final test.

For each model, compare both its 96 fitted rows and the 96 rows
it skipped with their original losses under the starting checkpoint.
The pool consists of the two complete endpoint schedules. The
skipped rows come from different source distributions for the
two endpoints. Use the common validation panels for ranking.
Validation deltas use the dense continuation as their reference.
Paired errors treat windows as the sampling unit.

## Isolate regularization and learning rate

Keep the half schedule fixed for this comparison, regardless of
which mix wins. Add the following options to the training command
for each seed. Each name starts an independent run.

```sh
--arms stronger_decay dropout early_ramp late_ramp
```

| Run | One change from half |
| --- | --- |
| stronger_decay | Raise AdamW weight decay from 0.01 to 0.1 on the same parameters. |
| dropout | Drop 5% of the normalized hidden features before the tied projection during training. |
| early_ramp | Reduce the learning rate linearly after update 8, ending at 10% of peak. |
| late_ramp | Start the same reduction after update 24. |

The first eight steps still warm up to the peak. All runs export
ordinary dense weights. The learning rate changes also reduce
the total step size, so differences can reflect weaker fitting.
Use the same per-seed thresholds as above with half as the control.
A smaller training gain alone does not establish better transfer.

After both stages finish, run the same evaluation command with
`haru.fresh_variants` as the module. It requires identical training
losses through the shared schedule prefix for each rate change.
It also repeats the mix scores to within 0.0000001 NLL and counts
changed predictions, fixes and regressions from the same logits.
The shared token scorer keeps a separate loss for every target.
Mix comparisons use dense as their reference. The four variants
use half. Each fit comparison uses all 96 half training rows.

See the [mix results](fresh_results.md) for both seeds and source counts.

## Repeat the selected comparison

Replace the module with `haru.fresh_repeat` after the first mix
evaluation. Train another original-source control and another half
mix from the same starting model. Take positions 7,680 through
7,775 from the unused part of the pilot shuffle. Draw new education
and June windows without replacement after removing the first
draw's indices. Check the actual window contents for exact repeats.

Keep the same three validation panels to isolate the effect of the
training draw. Apply the original threshold to both seeds again.
This checks sensitivity to training examples. An independent final
test still requires separate data.

## Audit shorter matches

Use `haru.window_overlap.overlap` on the original training array
with one Boolean inclusion mask per seed and the three validation
panels as arrays of the same token type. Replay each verified pilot
shuffle and mark only its first 390,656 windows. Use widths 8, 13
and 32. The four-token filter speeds up the scan. Count a match
only after comparing the entire span. Never cross a 257-token
window boundary. Count each matched validation position once even
if the same phrase occurred many times in training. Check the short
continuations separately using their training schedules.
