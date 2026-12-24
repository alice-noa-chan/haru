# Does a longer final shortlist improve Sora's answers?

Read the [two-seed results](width_results.md) for the changes in
loss, token ranking and public question accuracy.

The [coverage check](candidate_coverage.md) found more missing
targets by widening the final list than by adding guesses from
earlier blocks. Now test whether a trained head can use them.

## Freeze matched features

```sh
python -m haru.width_data --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/width-lab/1337
```

Repeat with 1338 in both paths. Read the next 512 unused training
rows after the value study. Use two distinct validation slices of
128 rows starting at offsets 7296 and 7424 in shuffle 671. Each row
supplies 128 targets. Keep all 32 guesses from the same dense pass.
For the 16-candidate control, take the first 16 columns, restore the
original fractional rank feature and mark later targets as outside.
Existing callers still default to 16.

Use identical starting weights, row order and optimizer settings.
Compare the combined 32-candidate reviewer against its 16-candidate
counterpart. Then compare it with a 32-candidate reviewer that sees
both context ranges without the earlier block scores. Check for
lower loss on both slices of both seeds. Report changes to the top
choice, first occurrences and targets ranked 17 through 32 separately.
Require better public accuracy on both seeds before recommending a
default change.

## Fit the eight matched reviewers

```sh
python -m haru.width_trial --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/width-lab/1337
```

At each width fit four versions. Draft uses only the final scores
and rank. Layers adds scores from blocks 4, 7 and 10. Split adds
nearby and distant occurrences to the draft features. Combined
uses all of these. Reuse the original four-epoch training recipe
and its seed 472. Apply each edit without the draft error guard.
Each version preserves the total probability of its list.

Also compare the grouped correction from the candidate study at
both widths. The restricted control takes the combined 32 model's
first 16 adjustments exactly as predicted and normalizes them over
the first 16 only. This keeps the trained weights and fractional
ranks fixed. It isolates the effect of letting the extra candidates
move. Report loss differences and paired standard errors across
windows. Count how often a rank from 17 through 32 wins and how
often that winner matches the target.

## Check multiple-choice transfer

```sh
python -m haru.width_public --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/width-lab/1337 --exclude runs/haru4-data/exclude
```

Add `--replicate` to score the second sample of 640 questions after
the first 512. Keep the fitted heads fixed. Sum each option's token
log probabilities and divide by its character count. The results
compare every policy with dense. Paired counts compare combined 32
with combined 16, restricted 32 with combined 32, and split 32 with
combined 32. Count a token score change only when the target's log
probability moves. A new score can still leave the answer unchanged.
