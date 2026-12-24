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
