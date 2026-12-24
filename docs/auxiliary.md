# Train a stronger intermediate prediction

See [the results](auxiliary_results.md) for final and intermediate
losses, the lighter coefficient and both public question samples.

The [pair study](duel_results.md) found no reliable public question
gain from changing a frozen model's guesses. Here we change the
training signal inside Sora. Inference still uses the ordinary
11-block dense decoder with 19,358,528 parameters.

All three runs optimize normal next-token loss plus 0.1 times an
extra cross entropy at block seven. The final normalization and
embedding are reused for the extra projection. Detach their output
weights on that path so its gradients reach the input embedding
and blocks one through seven. The normal prediction still trains
the full model.

| Arm | Extra prediction |
| --- | --- |
| early | Use block seven to predict the next token. |
| revisit | Apply block seven again and refine its residual before making the same prediction. |
| future | Predict the token two positions ahead from the first pass. |

For a sequence of 257 tokens the main loss scores indices 1 through
256. All extra losses score indices 2 through 256. The future arm
uses a prefix one token shorter than the others for each target.

The revisit arm keeps the input to block seven as its anchor.
Compute the original residual and a second residual at the first
output. Add 75% of the first and 25% of the second to the anchor.
Only the extra loss reads this result. The main branch continues
with the first output. An optional evaluation can also feed the
refinement into block eight to test the cost of changing inference.

## Continue the two 100M-token pilots

Set `OMP_NUM_THREADS=4` and `MKL_NUM_THREADS=4` to match the
[existing dense controls](joint_results.md). Then run the following
command and repeat with 1338 in all three paths.

```sh
python -m haru.aux_train --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --control runs/joint-continue-1337 --output runs/aux-lab/1337
```

Use 48 updates of two windows, an eight-step warmup and AdamW at
0.00005. Each run trains on 24,576 main targets and reuses 24,480
of those targets for its extra loss. Do not count them as new text.
Check the control file, shuffle, software version, initial loss and
CPU thread count. Select individual arms with `--arms` if needed.

The main comparison is early supervision against continued dense.
The second comparison asks whether revisiting the block improves
over early supervision. Also check the two-step target. Require at
least 0.01 lower final mean loss against dense on both seeds and
both validation slices before promoting an objective. Record block
seven's own next-token loss separately. Better intermediate
predictions alone do not meet the requirement.

## Evaluate the output and the intermediate layer

```sh
python -m haru.aux_eval --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --control runs/joint-continue-1337 --output runs/aux-lab/1337
```

Use validation shuffle 671 at offsets 7808 through 7935, divided
into two slices of 64 windows. All scores use next-token labels
even for the future arm. Measure the ordinary dense output and
the block-seven prediction against the matching control. For the
revisit checkpoint also measure its second prediction and the
effect of passing that prediction's state into block eight.
The injected path is a diagnostic. It uses an extra block call
and differs from the main path seen during training.

## Check public questions

```sh
python -m haru.aux_public --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --control runs/joint-continue-1337 --output runs/aux-lab/1337 --exclude runs/haru4-data/exclude
```

Use the 640 questions from the joint study. Add `--additional` for
the other 512 questions. The two samples share no rows. Each option
uses the sum of token log probabilities divided by character count.
Use ordinary dense inference for all four models. Record changes
against continued dense and compare revisit with early directly.

These are development samples used in earlier studies.

## Check a smaller weight

The first early run improved the intermediate prediction and hurt
the final output. Repeat the training command with `--arms early_001`
to apply a weight of 0.001 to the same auxiliary loss. This is a
follow-up choice made after seeing the original results. Keep the
unchanged dense continuation as the reference. Test the new weight
on a separate English slice and on the June 2026 sample before
considering any additional public evaluation.

## Compare against unseen pilot rows and separate hosts

```sh
python -m haru.aux_transfer --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --control runs/joint-continue-1337 --output runs/aux-lab/1337 --recent runs/recent-2026-25
```

Use 64 validation rows from offset 7936 of the original shuffle.
For the [June sample](recent_data.md), take one first window from
each of 64 randomly selected validation hosts. Verify the file
hashes, tokenizer, vocabulary and window size. Compare all arms
against continued dense within each sample. The June test measures
language modeling on another source. It cannot tell whether a
model knows facts published in June.
