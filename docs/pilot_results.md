# Pretraining decisions for Sora and Haru

Keep the 11-block dense Sora checkpoint as the reference. Leave extra
reasoning off by default. The following CPU studies are small comparisons
on existing pilot weights. They do not estimate a leaderboard rank.
See [the protocols and commands](pilot_trials.md) to repeat the trials.

## English data mix

Each arm updated only the last two blocks on 24,576 new targets from
the filtered sample. The table shows enriched minus uniform negative
log likelihood in nats. Lower is better. Each entry uses the same 32
validation windows per group across both seeds. The number in parentheses
is the standard error of the paired difference across windows.

| Validation group | [Seed 1337](../results/pretraining/mix_1337.json) | [Seed 1338](../results/pretraining/mix_1338.json) |
| --- | ---: | ---: |
| Random | −0.000099 (0.000441) | −0.000403 (0.000557) |
| Science cues | −0.001314 (0.000460) | −0.000510 (0.000606) |
| Procedure cues | −0.000806 (0.000504) | +0.000299 (0.000440) |

Science loss moved in the same direction twice. Procedure loss did not.
The cue words are a coarse filter. Several rows can share a document,
and the two seeds share the evaluation rows. Do not infer a reliable
improvement or commit to a 25% science and 25% procedure allocation.

## Recurrent recall

These heads bring the model to 19,412,197 parameters. Each four-question
group swaps two facts and asks about both subjects. The score counts
groups with all four forced choices correct. There are 48 groups per
held-out form. The table uses medium effort. Each cell shows base seed
[1337](../results/pretraining/recall_1337.json) followed by
[1338](../results/pretraining/recall_1338.json).

| Arm | Familiar wording | Paraphrase | Extra person | Question first | English NLL change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Content | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | +0.01548 / −0.00149 |
| Links | 1 / 2 | 0 / 0 | 0 / 0 | 0 / 0 | +0.01089 / +0.01102 |
| Paired | 24 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | −0.00421 / −0.00320 |
| Protected | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | −0.00043 / −0.00242 |

The paired head scored 24 and zero familiar groups respectively at
every positive budget from one to eight reads. More reads failed to
resolve the difference. Across all four budgets and all four heads,
no head solved more than one group across the three altered forms per
seed and budget. The English comparison uses one target after each of
512 ordinary prefixes, so small changes are uncertain.

## First public-task sample

Each count is out of 128 validation questions. Both seeds used the
same sample, with character-normalized answer scores. The reports
for [1337](../results/pretraining/mix_transfer_1337.json) and
[1338](../results/pretraining/mix_transfer_1338.json) include changed
answers, fixes and regressions.

| Variant | ARC-Easy 1337 / 1338 | PIQA 1337 / 1338 |
| --- | ---: | ---: |
| Dense | 40 / 40 | 69 / 67 |
| Uniform replay | 40 / 40 | 69 / 69 |
| Enriched replay | 40 / 40 | 69 / 68 |
| Protected recall | 39 / 39 | 69 / 67 |

The science loss change did not improve ARC-Easy accuracy. Retain uniform
sampling as a control and leave the recurrent recall head experimental.
