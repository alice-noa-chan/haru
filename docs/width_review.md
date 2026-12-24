# Does a longer final shortlist improve Sora's answers?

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
