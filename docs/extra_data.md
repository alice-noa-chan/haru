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

## Verified local build

| Source | Training targets | Validation targets |
| --- | ---: | ---: |
| Local FineWeb-Edu | 80,676,864 | 2,850,560 |
| June 2026 Ultra-FineWeb | 9,016,320 | 444,672 |
| Combined | 89,693,184 | 3,295,232 |

The [manifest](../results/corpus/sora-extra.json) records 350,364
training windows and 12,872 validation windows. We verified the
Sora loader, replayed both shuffles and compared every output row
with its source. The new windows had no exact repeats within or
across splits or against either original pilot split. The original
training file itself had 22 repeated windows beyond the first
occurrence. We left the original files unchanged.

Keep `runs/sora-extra` local. Validation windows used to select
models become development data. Reserve separate questions and
unseen documents for the final check.
