# Can fresh English examples reduce overfitting?

We ran the [predefined mix comparison](fresh_trial.md) on two Sora
pilots. Each continuation saw 96 training windows once. The starting
models had already processed 100,007,936 targets per seed. No weights
in the reference pilots changed.

## First draw

Each entry gives seed 1337 followed by 1338. Negative differences
mean lower loss than the continued dense control. Every validation
source contributed 64 windows or 16,384 next-token targets.

| Mix | Pilot validation | Education validation | June validation | Equal source mean |
| --- | ---: | ---: | ---: | ---: |
| Half | +0.001185 / -0.000852 | -0.001519 / -0.003933 | -0.003359 / -0.002091 | -0.001231 / -0.002292 |
| Fresh | +0.002130 / +0.001364 | -0.001909 / -0.004236 | -0.005213 / -0.003119 | -0.001664 / -0.001997 |

Half passed the initial screen on both seeds. Fresh missed the
pilot-source limit by 0.000130 on seed 1337. Both improved loss on
the two additional sources. The threshold is a practical screening
rule. It does not prove the two mixes differ. The estimated standard
errors of the source means for half were 0.000578 and 0.000650,
assuming independent windows across groups. Both seeds used the
same development panels.

## Fit to individual examples

Here the reference is the starting 100M-token pilot for each seed.
We evaluated the 96 rows used in an update and the other 96 rows
in the combined training pool. The latter are a diagnostic sample
whose source mix varies across arms.

| Mix | Change on fitted rows | Change on skipped rows |
| --- | ---: | ---: |
| Original | -0.165980 / -0.165880 | -0.002351 / -0.000169 |
| Half | -0.167060 / -0.168728 | -0.001996 / -0.001946 |
| Fresh | -0.166900 / -0.170076 | -0.001282 / +0.000092 |

Changing sources did little to narrow this difference. It changed
which text the model handled better. See the first draw for
[1337](../results/fresh/mix-1337.json) and
[1338](../results/fresh/mix-1338.json). The short run cannot
establish the best ratio for a full training run.
