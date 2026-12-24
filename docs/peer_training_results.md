# Does joint training improve the peer?

Keep the dense default. The [joint experiment](peer_training.md)
missed the target of reducing validation loss by 0.01 on both seeds.
Training changed the backbone much more than accepting advice changed
its final answers. See [seed 1337](../results/paired/focus-1337.json)
and [seed 1338](../results/paired/focus-1338.json).

## What we compared

We trained both branches from scratch for 96 updates on 49,152 English
targets per seed. The 100M-token pilot supplied only data identity and
shuffle information. The saved [dense controls](joint_results.md)
used the same initialization and training windows. Starting draft
losses matched exactly at 9.067621 and 9.095144. The controls used
four CPU threads. The new runs used one. They matched token counts
but consumed different amounts of compute.

The new model has 19,929,600 parameters before fitting the four linear
stopping rules. Together those rules add 104 parameters. Calibration
used another 4,096 training targets per seed. Evaluation used the same
16,384 validation targets in 64 windows on both seeds. Cells give
results for 1337 followed by 1338. Lower negative log likelihood (NLL)
is better.

## Error-weighted training compared with the separate dense model

| Prediction | Mean NLL | NLL change | Correct tokens |
| --- | ---: | ---: | ---: |
| Dense control | 7.142832 / 7.136906 | 0 / 0 | 1,234 / 1,114 |
| Joint model with peer off | 7.196873 / 7.128790 | +0.054041 / -0.008116 | 1,151 / 1,236 |
| One pass, fixed blend | 7.195218 / 7.128677 | +0.052386 / -0.008229 | 1,152 / 1,234 |
| Two passes, fixed blend | 7.196030 / 7.128864 | +0.053198 / -0.008042 | 1,152 / 1,235 |
| Four passes, fixed blend | 7.196642 / 7.128998 | +0.053809 / -0.007908 | 1,152 / 1,237 |
| Eight passes, fixed blend | 7.196831 / 7.129036 | +0.053998 / -0.007870 | 1,152 / 1,237 |
| Adaptive, up to eight passes | 7.195151 / 7.128673 | +0.052318 / -0.008233 | 1,152 / 1,234 |

The adaptive comparison had paired standard errors of 0.006422 and
0.005789 across windows. The first seed lost 82 correct tokens and
the second gained 120. These are very early models. Two training
seeds do not establish the long-run effect.

## Compare against the same model's draft

Adaptive review reduced mean NLL by 0.001722 and 0.000117 against
its own draft. It fixed one token and lost none on seed 1337.
It fixed two and lost four on seed 1338. The fixed one-pass blend
and adaptive strategy had identical counts of correct tokens on
each seed. The extra passes had little effect on average loss.

| Passes used | Positions on 1337 | Positions on 1338 |
| ---: | ---: | ---: |
| 1 | 15,324 | 15,333 |
| 2 | 632 | 341 |
| 4 | 1 | 348 |
| 8 | 427 | 362 |

The rule requested 1.22 and 1.24 passes on average. It accepted a
blend at 14,960 and 6,876 positions respectively. Accepting a blend
can shift probabilities while keeping the same top token. These
are per-position decisions. Evaluation computed all passes for the
comparison. No GPU speedup was measured.

## What happens without error weighting?

We repeated the 96 updates with uniform peer loss on
[seed 1337](../results/paired/uniform-1337.json) and
[seed 1338](../results/paired/uniform-1338.json). Both arms used one
CPU thread. We verified that the first draft losses, training order,
calibration rows, validation rows and dense controls matched.

| Uniform training | Mean NLL | Change from dense | Correct tokens |
| --- | ---: | ---: | ---: |
| Peer off | 7.142636 / 7.116145 | -0.000196 / -0.020761 | 1,227 / 1,174 |
| One pass, peer alone | 7.139318 / 7.111033 | -0.003514 / -0.025873 | 1,231 / 1,176 |
| One pass, fixed blend | 7.141766 / 7.114793 | -0.001067 / -0.022113 | 1,229 / 1,174 |
| Two passes, fixed blend | 7.142411 / 7.115933 | -0.000421 / -0.020973 | 1,229 / 1,175 |
| Four passes, fixed blend | 7.142907 / 7.116777 | +0.000074 / -0.020129 | 1,228 / 1,174 |
| Eight passes, fixed blend | 7.143066 / 7.117033 | +0.000233 / -0.019873 | 1,228 / 1,174 |
| Adaptive | 7.141429 / 7.114896 | -0.001404 / -0.022010 | 1,229 / 1,175 |

Uniform training reduced adaptive NLL by 0.053722 and 0.013776
relative to error weighting. Correct counts changed by +77 and -59.
Against dense, the adaptive differences had paired standard errors
of 0.005367 and 0.007131. Only the second seed cleared the 0.01
threshold. Most of its improvement was already present with review off.

Compared with their own drafts, the uniform models reduced NLL by
0.001208 and 0.001248. Adaptive review fixed three tokens and lost
one on the first seed. It fixed one and lost none on the second.
The rules requested 2.43 and 1.14 passes on average. The one-pass
peer alone had the lowest mean loss on both seeds. This secondary
comparison gives little reason to spend more passes here.

## Limits

Shared gradients and global gradient clipping can both affect the
draft. The two short runs per objective cannot establish which
effect will persist over longer training. No public questions or
leaderboard submissions were part of this scratch comparison.
