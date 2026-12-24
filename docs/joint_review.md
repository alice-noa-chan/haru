# Joint training with a vocabulary reviewer

See [the results](joint_results.md) for the measured effects of training
the backbone and applying the edit.

The [frozen reviewer](intervention_results.md) often assigned more probability
to the answer at quarter strength. Here the correction can also change how
the dense blocks learn. Keep all eleven Sora blocks and the tied embedding.
Add a rank-64 projection fed from block five or the final normalized state.
Both versions have 19,407,680 parameters. They start with zero correction.

Training uses the corrected next-token loss. We add one quarter of the
bounded correction before the vocabulary projection. This needs only one
output projection per training step. At evaluation, compare the corrected
output with the unedited output from the same weights and with a separately
trained dense control. The first comparison measures the immediate effect
of the edit. The second includes any change to what the backbone learned.
The default Sora model and its checkpoints stay unchanged.

## Fit both controls and reviewers

Run the following command with the original filtered sample.

```sh
python -m haru.joint_trial --plan scratch --data runs/haru4-data/clean --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --output runs/joint-scratch-1337
```

Repeat for 1338, then replace scratch with continue in both arguments.
Use four CPU threads and fresh output folders. Scratch uses the pilot
only to verify the data and replay its shuffle. It initializes all weights
from the seed. Continue trains every parameter from the 100M-token pilot
and starts a fresh optimizer. The pilot file stays read-only.

Skip 5,432 unused training windows reserved by earlier studies. Use the
next 192 windows for scratch and the following 96 for continuation. Each
update uses two 256-token rows. For each seed and plan, keep initial
dense weights, order and optimizer settings identical across all three
arms. Train with AdamW, betas 0.9 and 0.95, weight decay 0.01, gradient
norm limit 1 and eight warmup steps. Peak learning rates are 0.0008 from
scratch, 0.00005 for continuation and 0.002 for the reviewer. These short
CPU checks use a different optimizer schedule from the long Muon pilot.

Use the quarter edit from block five as the primary comparison. Use the
final block as an equal-size alternative. Report both against dense and
their own unedited state over the next 128 validation rows of shuffle
671 starting at index 1664. Require a loss reduction of at least 0.01
on both seeds before considering a change to the default. Check the same
640 development questions on the continued models. The scratch runs
only measure early training dynamics.

## Measure what changed

```sh
python -m haru.joint_eval --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --run runs/joint-continue-1337 --output runs/joint-continue-1337/english.json
```

Repeat for every training folder and its matching pilot. Score all 256
targets per row. Compute the standard error of the mean loss difference
over 128 paired windows. A name ending in `_off` uses the trained backbone
with no edit. In `against_dense` compare every path with the independently
trained dense control. In `against_own_draft` compare each reviewer with
its own unedited prediction. For continuation also score the unchanged
pilot so that a worse dense continuation cannot hide a loss of quality.

## Check public tasks after continuation

```sh
python -m haru.joint_transfer --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --run runs/joint-continue-1337 --exclude runs/haru4-data/exclude --output runs/joint-continue-1337/public.json
```

Repeat for 1338. Use the previous 160 development questions per task and
character-normalized answer scores. The output includes the original pilot
and both trained backbones with the edit disabled. The results table uses
the continued dense control. The paired table uses each reviewer's own
draft and compares the continued dense model with the original pilot.
The accepted count is the number of answer positions with the edit on.
Use these data for diagnosis only. The samples have been evaluated before.

## Follow changes to a fact

Repeat the continuation English command with `haru.joint_pairs` and a
fresh `pairs.json` output. This diagnostic uses the same 80 pairs as the
[earlier reasoning check](../V4.md#optional-review-on-a-frozen-dense-model).
Each prompt has two options. The second prompt changes which one is correct.
Normalize log likelihood by the number of answer tokens as in the original
test. A strict success requires both answers to be right. As a secondary
measure, subtract the preference for the first answer on the second prompt
from its preference on the first prompt. A positive change counts as the
right direction even if both prompts still favor the same option. Report
these separately so a small change cannot count as solving the pair.

## Repeat the early training measurement

The first scratch seed showed lower loss with the block-five edit
disabled after training. Check both scratch seeds on another set of
128 windows. Rerun the English command with the corresponding scratch
folder, add `--confirm` and use `confirmation.json` as the output.
Keep all three models fixed. Select rows 1792 through 1919 of shuffle
671. Compare the block-five backbone with and without its edit against
the independent control. Keep the final block in the report as a
comparison. The second sample tests sensitivity to the validation rows.
It cannot replace a new training seed or a longer run.
