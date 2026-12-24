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
