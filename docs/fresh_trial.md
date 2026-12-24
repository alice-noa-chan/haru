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
