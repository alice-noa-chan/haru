# One local Sora sample from the two extra sources

Prepare the [June web data](recent_data.md) first. Then prepare the
[educational data](education_data.md) with the June sample available
for duplicate checks. Keep both sets of source metadata for attribution.

```sh
python -m haru.extra_data --pilot runs/haru4-data/clean --education runs/education-extra --recent runs/recent-2026-25 --output runs/sora-extra
```

This produces an additional sample with the standard Sora vocabulary
and 256 prediction targets per window. The original pilot contributes
its tokenizer and a list of windows to exclude. The two source
directories remain unchanged. Verify their hashes and lineage before
combining them. A repeated 257-token window, a padding token or an
invalid token stops the build. A complete sample has a manifest.

Use each new window exactly once. Preserve the existing train and
validation assignments. Shuffle each split independently with a fixed
seed. Record the source counts and order hashes so a reader can replay
the shuffle. The mix reflects the usable size of each source. There is
no oversampling. A later experiment can choose another mix using the
separate source files. Do not count those files again when estimating
the amount of unique data.

The June dates are collection dates. Neither the source scores nor
the overlap checks guarantee that every passage is accurate, safe to
publish or unrelated to every possible evaluation question.
