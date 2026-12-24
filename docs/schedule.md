# When to remove the training reviewer

The [joint study](joint_results.md) found a small early gain after removing
the block-five reviewer. Measure dense predictions at every comparison.
Keep all eleven blocks. A zero strength skips the entire reviewer. A nonzero
strength scales its bounded hidden correction before the shared projection.

The primary comparison is cosine decay from 0.25 to zero against dense.
The first screen also tests constant 0.25, linear decay, a switch off
halfway through training and its reverse. With an even number of updates,
linear, cosine, early, late and constant 0.125 have the same total strength.
Test 0.5 as a larger dose. Two controls keep the quarter edit and either
read the final state or stop gradients from flowing back through the
block-five input. Stopping that gradient still trains the reviewer and
leaves the main dense path trainable.

Look for at least 0.01 lower unedited validation loss on both seeds.
Use a separate sample and longer training to check promising results.
A screen can identify candidates but cannot establish a leaderboard rank.

## First screen

Run the command once per seed with a fresh output folder.

```sh
python -m haru.schedule_trial --device cuda --data clean --output screen-1337 --seed 1337
```

Use seeds 1337 and 1338. Each arm starts from the same dense weights
within a seed and trains on the same 524,288 targets in 128 updates.
Use 16 rows of 256 targets per batch, 16 warmup updates, Muon at 0.01
for dense hidden matrices and AdamW at 0.0008 for embeddings and norms.
Use AdamW at 0.002 for the reviewer. Clip the global gradient norm at one.
Score the unedited model on 64 validation rows after 32, 64 and 128
updates. These start at index 1920 of the same validation shuffle as
the previous study. Store per-window loss to allow paired comparisons.
Use `--order-seed` to change the training order independently of the
weight seed. Use `--muon 0` for AdamW alone. The optional `--save`
writes only the dense backbone with the trial settings and arm identity.

Use native FP16 with loss scaling and efficient SDPA on T4. On CUDA
devices with compute capability 8 or above use BF16 and Flash SDPA.
CPU checks use FP32 and math SDPA. An initial T4 check selected emulated
BF16. We stopped it before the first arm finished and excluded it.

## Paired comparisons

Run `python -m haru.schedule_compare screen-1337 summary-1337.json`
for each run directory. Keep the summary outside the input directory.
Check the common sample hashes, order, first loss, settings and checkpoint
coverage. Subtract the dense loss on each window before computing the
mean and its standard error. These standard errors describe variation
across windows for a fixed pair of models. Only independent training
runs can show sensitivity to initialization.

## Sensitivity checks

Keep the same architecture and window count. Test the primary cosine
schedule and the constant quarter edit against dense. Run both seeds
with each of the following changes separately. Keep the other settings
at the first screen values. Keep this validation sample fixed to isolate
training changes.

| Check | Extra flags |
| --- | --- |
| Swap the two orders | `--order-seed 1338` on seed 1337 and the reverse on seed 1338 |
| Half base rates | `--lr 0.0004 --muon 0.005` |
| AdamW alone | `--muon 0` |

Use `--arms dense cosine constant` in each run. The reviewer rate stays
at 0.002. The order swap changes both the examples seen and their order
because we sample a small prefix of a full permutation.

## Longer comparison

Keep cosine as the primary choice even if another schedule wins a short
run. Use `--steps 320 --batch 32 --warmup 40 --offset 1984 --rows 256
--arms dense cosine --save` with both seeds. This gives 2,621,440 targets
per arm. The 256 validation windows follow the 64 screen windows. This
comparison changes the batch and warmup toward the original pilot recipe.
It checks whether a gain survives those conditions. It cannot identify
the individual effect of each change. Score each saved dense backbone
on the [same development tasks](domain.md#compare-exported-dense-weights).

## Dense optimizer checks

Use the original 128-update dense runs as controls. Keep 16 rows per
update and the same data and seeds. Raise the embedding and normalization
learning rate from 0.0008 to 0.0012, the hidden matrix learning rate from
0.01 to 0.015, or both. These three trials complete a two-by-two comparison.
Use `--arms dense` with the corresponding `--lr` and `--muon` values.

The first AdamW-only controls took about 12.4 seconds versus about 22
seconds for Muon. Run `--arms dense --muon 0 --steps 224` on both seeds.
This uses 1.75 times as many tokens. Compare the measured loop durations,
including the three internal evaluations. Treat it as an approximate
time match on this machine. It cannot predict another GPU's throughput.

## Restart check

Use `python -m haru.pilot_restart --data clean --output restart --device cuda`.
Run the actual named Sora pilot for eight updates of 64 windows each.
Repeat with a stop after update four. Start the resume in a fresh process
and verify both optimizer states and the FP16 loss scaler were saved.
Compare every final tensor, the order hash, the training settings and
validation losses. This short run checks recovery on the current machine.
The pilot caps its warmup at the number of updates. It cannot establish
that eight steps are enough to judge training quality.

## Independent training seed

After both longer runs reduced loss but only one met the cutoff, we
reserved seed 1339. Repeat the 320-update, 32-row comparison with
`--seed 1339 --offset 2240 --rows 256`. Keep every other flag the same.
The new windows do not intersect the preceding training-schedule tests
or the random topic slice. They come from the existing pilot validation
split. Use the same 0.01 loss threshold. Check both development samples
again without picking a different checkpoint.

## Confirm a higher embedding rate

On the first short run, raising the AdamW rate alone reduced loss by
more than 0.05. If both seeds improve by at least 0.01 at step 128, repeat
the higher rate on the 320-update comparison using `--arms dense --lr 0.0012`.
Keep Muon at 0.01. Reuse the matched dense controls with the same order,
seed, batch, warmup and validation rows. These rows differ from the short
screen. Evaluate the new exports on both public development samples.
Require at least 0.01 lower loss per seed to keep the higher rate as a
candidate. This check can justify a longer pilot but cannot establish
a safe rate for full training.

## Frequency check

Use the exported dense, cosine and higher-rate weights from each
320-update run. Count each token as a target over the complete filtered
training split. Rank by decreasing frequency and break ties by token ID.
Group ranks 1 to 512, 513 to 2048 and 2049 to 8192. These groups describe
token frequency in the corpus. They do not describe word difficulty.

Use the same 128 validation windows for every model. Skip the first 2,688
rows of shuffle 671 and exclude both topic probes. Score 32,768 targets
on CPU in FP32. This follow-up checks whether the differences are confined
to common tokens. The rows are separate from the schedule study and come
from the same historical validation split.

```sh
python -m haru.frequency_probe --data clean --plan plan-1337.json --output probe.json longer-1337/dense.pt longer-1337/cosine.pt ratecheck-1337/dense.pt
```

## Check the original pilot batch size

Both longer runs improved by more than 0.05 at 0.0012. Test that rate
with the original batch size of 64. Use the normal Sora command. Limit
each run to 320 updates. Keep the pilot's 40 warmup steps, hidden rate
of 0.01, sample and seed. Use the first 1,024 validation rows. Compare
with the recorded step-320 loss in each original 100M-token checkpoint.
Verify the first 20,480 training row IDs by replaying the original
shuffle. The original pilots have longer schedules, but their rate stays
constant after warmup. Neither schedule depends on the final update
count after warmup. This is a historical comparison on a previously
used sample. We do not have paired per-window losses for the old run.

```sh
python -m haru.v4_pilot --profile sora --data clean --output pilot-rate-1337 --seed 1337 --device cuda --batch 64 --updates 320 --warmup 40 --eval-rows 1024 --muon-lr 0.01 --lr 0.0012
```
