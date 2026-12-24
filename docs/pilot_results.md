# Pretraining decisions for Sora and Haru

Keep the 11-block dense Sora checkpoint as the reference. Leave extra
reasoning off by default. The following CPU studies are small comparisons
on existing pilot weights. They do not estimate a leaderboard rank.
See [the protocols and commands](pilot_trials.md) to repeat the trials.
The [later GPU study](pilot_decision.md) revisits sampling, arithmetic
and training-only review while updating the entire decoder.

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

## Associating repeated words with nearby facts

The second head adds 4,609 parameters and a fixed 40,960-value token
table to the dense decoder. The practice examples mention people and
places. The test examples also include roles and objects. Counts are
complete groups out of 48 for seeds
[1337](../results/pretraining/association_1337.json) and
[1338](../results/pretraining/association_1338.json).

| Training condition | Familiar | Paraphrase | Objects | Object first | Interruption | English NLL change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Six forms without repeat counts | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | +0.01393 / +0.01061 |
| Two forms | 48 / 48 | 0 / 0 | 3 / 0 | 0 / 0 | 0 / 0 | +0.01243 / +0.01334 |
| Six forms | 48 / 48 | 48 / 48 | 48 / 43 | 0 / 0 | 48 / 42 | +0.04715 / +0.01482 |
| Six forms without retention loss | 48 / 48 | 48 / 48 | 48 / 48 | 0 / 0 | 36 / 34 | +0.43049 / +0.41947 |

The six-form reader also solved all 48 place groups on both seeds with
a distractor or a question before the facts. On paraphrases it picked
the correct token from the full vocabulary on all 192 prompts per seed.
On objects it picked 192 and 180 respectively. The reader can recognize
a repeated word and favor a nearby source token. It failed when the
object preceded the subject. The large ordinary English loss increase
without retention shows the cost of encouraging copying everywhere.

## Changing word order

The next experiment widened the right context of each source from three
to six already-visible neighbors. The mixed arm changed half the practice
groups to put places before names. The crossed wording includes one fact
in each direction in the same paragraph. The English targets are a fresh
set of 512 prefixes. The reports for
[1337](../results/pretraining/order_1337.json) and
[1338](../results/pretraining/order_1338.json) also include the exact cutoffs.

| Arm | Objects | Object first | Crossed | English top-1 changes | English NLL change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original order | 48 / 48 | 0 / 0 | 3 / 6 | 29 / 40 | +0.03943 / +0.08312 |
| Original with cutoff | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | +0.00055 / +0.00594 |
| Mixed | 48 / 35 | 14 / 46 | 2 / 8 | 48 / 29 | +0.06608 / +0.03442 |
| Mixed with cutoff | 0 / 2 | 0 / 1 | 0 / 0 | 1 / 2 | +0.00370 / +0.00761 |

The cutoff prevented many unwanted changes and also rejected most
useful corrections. It was set from the training prefixes alone. The
mixed reader learned some reversed examples but still failed to track
both directions reliably within one paragraph.

## Second public-task sample

We removed the first set of validation row indices and drew another
128 questions per task. These results for
[1337](../results/pretraining/order_transfer_1337.json) and
[1338](../results/pretraining/order_transfer_1338.json) should only be
compared within this table.

| Variant | ARC-Easy 1337 / 1338 | PIQA 1337 / 1338 |
| --- | ---: | ---: |
| Dense | 34 / 33 | 72 / 69 |
| Mixed | 34 / 32 | 70 / 71 |
| Mixed with cutoff | 34 / 33 | 72 / 70 |

The unrestricted reader fixed four PIQA answers per seed and broke six
and two respectively. The guarded reader changed just one answer across
the two tasks and two seeds. That answer was a fix. It provides too
little evidence to adopt the reader. The two seeds use the same questions,
and PIQA validation already appeared in the earlier full evaluation.

## When copying gives the wrong answer

We reused the mixed reader and its cutoff without further training.
This time the scores count individual forced choices for
[1337](../results/pretraining/negative_1337.json) and
[1338](../results/pretraining/negative_1338.json).

| Task | Dense | Mixed | Mixed with cutoff |
| --- | ---: | ---: | ---: |
| Original objects, out of 192 | 95 / 100 | 192 / 186 | 95 / 142 |
| Repeat an irrelevant role, out of 192 | 94 / 100 | 97 / 96 | 94 / 96 |
| New coin count absent, out of 140 | 73 / 70 | 19 / 60 | 73 / 70 |

Adding one sentence about the other person erased most of the gain on
objects. In the coin task the reader rewarded the old count. It broke 54
and 10 correct choices respectively and fixed none. The cutoff preserved
the dense decisions on coins. No variant selected the new coin count as
its top prediction over the full vocabulary on any question. Forced
choice accuracy here provides no evidence of arithmetic generation.

The small reader can recover a source token when repetition points to
it. The same signal can be actively harmful when the question requires
an update. Keep this feature out of default training and inference.

## Haru story batching

The [two-thread CPU check](../results/pretraining/story_microbatch.json)
used a one-update Haru checkpoint. The training sample contains 859,901
real predictions. Only the position counts cover the full sample.
Timings use one 16-row update split into four microbatches, with three
rounds after warmup. The table gives median forward and backward time.

| Method | Decoder positions | Seconds | Relative gradient error |
| --- | ---: | ---: | ---: |
| Fixed width | 1,064,576 | 2.616 | 0 |
| Project real targets | 1,064,576 | 2.577 | 1.83 × 10⁻⁸ |
| Sort and trim inside each update | 942,688 | 2.324 | 3.18 × 10⁻⁷ |

Sorting and trimming removed 121,888 padded positions, or 11.45% of
the original total. The median time decreased by 11.17% on this CPU
sample. All methods gave the same loss to six decimal places. The
pilot also completed a separate optimizer step with 1,698 real targets.
A test on a small model verified exact resume across two updates.
Use `--batch 16 --story-microbatch 4` to try the option. Keep it optional
until GPU timing is available. This check says nothing about story quality.

## Decision before full training

Retain the 19,358,528-parameter dense model, the existing tokenizer
for each language and the independent model profiles. Leave the new
readers and domain heuristics out of the default recipe. The most useful
training signal in these experiments was variation in wording, paired
with checks for distractors, word order and questions that require a new
answer. The current experiments do not establish a top-ten model.
No large training run or release was started.
