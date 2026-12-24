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
