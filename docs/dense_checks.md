# Checks before a large training run

The dense model completed the local CPU checks. No full training run
started. Both 100M studies used random weights and made zero optimizer
updates. Use the [commands in the model guide](models.md) to repeat the
checks. The [saved report](../results/dense_checks.json) includes the
input hashes, settings, gradient norms and generated examples.

## What changed in the data

The small Korean sample contains 8,000 training stories and 1,000
validation stories. The two rows below use the same tokenizer and text.

| Split rule at width 128 | Training targets | Validation targets | Shortest row in targets | Validation rows also in training |
| --- | ---: | ---: | ---: | ---: |
| Fill the first row first | 859,901 | 108,831 | 1 | 15 |
| Balance the last two rows | 859,901 | 108,831 | 64 | 0 |

The original matches covered only 23 targets. No match had more than
five targets. The new split gives those endings more context. It does
not prove that all stories are unique or that the model writes better.

For English, we inspected the first 1,024 documents from the local
FineWeb sample. Filtering removed ten prompt overlaps and two invalid
documents. Of the remaining documents, 991 went to training and 21 to
validation. At width 256 the original rule kept 1,024,768 training
targets and ten EOS targets. With `--keep-endings` the same documents
gave 1,158,691 training targets and 991 EOS targets.

The 20M English smoke test stopped after one update and resumed for
one more. It used 1,382 real targets, a batch of three, groups of two,
block recomputation and a loss chunk of 128. This tested recovery
through both optimizers. Two updates cannot measure language quality.

## What the larger models ran

Each 98,752,000-parameter model used its own 16,384-entry tokenizer.
The checks ran in FP32 with PyTorch 2.12.1 on CPU. Both used seed 1337,
two rows, one row per pass, block recomputation and a loss chunk of 64.
These are [one-batch checks](models.md#check-a-batch-without-updating-the-model).

| Profile | Row width | Available training targets | Targets checked | Gradient norm before clipping |
| --- | ---: | ---: | ---: | ---: |
| haru-100m | 256 | 800,913 | 198 | 40.74 |
| sora-100m | 512 | 1,049,012 | 826 | 21.91 |

Every trainable weight received a finite gradient. Neither sample
contained an exact validation row in training. The samples are too small
for a large run. A separate [synthetic check](models.md#small-korean-pilot-and-synthetic-scale-check)
tested the last position of the 2,048-token context during inference.
The real batches above used shorter contexts.

## What the Korean pilot still gets wrong

The 20M Korean pilot saw only 20,132 training targets. Its validation
loss fell, but it got only 47 of 96 individual choices right. It got
both answers right in **zero of 48 pairs**. In 47 pairs it picked the
same answer even after the story changed. Across four greedy samples,
85 of 116 four-token sequences repeated an earlier sequence in the same
continuation. The [story check](models.md#check-korean-story-continuity)
records the prompts and answers. Keep these prompts out of training.

## Does the model respond to the changed fact?

The [score check](models.md#measure-how-much-a-changed-fact-moves-the-scores)
compared the original seed, the saved state at update 24 and the model
at update 48. The table reports mean absolute values in nats per answer
token. A pair passes only when both stories favor the correct answer.

| Update | Shared preference | Response to the fact | Moved the right way | Pairs passed |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.2202 | 0.0255 | 24/48 | 2/48 |
| 24 | 0.5556 | 0.0179 | 29/48 | 0/48 |
| 48 | 0.8678 | 0.0249 | 22/48 | 0/48 |

At update 48 the mean shared preference was about 35 times the mean
response. Subtracting each answer's score on the question alone still
gave zero passes. A preference shared by both stories can come from
the words in the stories as well as from the question.

## Can a short practice run help?

Four [practice runs](models.md#train-on-separate-practice-pairs) started
from update 48. Each changed only 2,213,376 attention parameters for 24
steps. We measured ordinary story loss on the same 1,697 targets from
validation rows 80 through 95. Lower loss is better. All other columns
count pairs where both answers won. The new names column uses the same
sentence patterns as practice. The fixed check uses different wording.

| Training signal | Story loss | Practice | New names | Fixed check |
| --- | ---: | ---: | ---: | ---: |
| Original checkpoint | 6.7072 | 4/72 | 0/36 | 0/48 |
| Correct answer text | 6.9892 | 1/72 | 0/36 | 1/48 |
| Correct answer text and ranking | 7.0225 | 21/72 | 6/36 | 0/48 |
| Ordinary stories | 6.7112 | 0/72 | 0/36 | 0/48 |
| Ordinary stories and ranking | 6.7073 | 44/72 | 6/36 | 0/48 |

Replaying 2,452 ordinary training targets alongside ranking kept
validation loss close to the original value. All six passes with new
names came from the window task in both ranking runs. Neither run
passed a single new color or handoff pair. On the fixed check, the
model trained with ordinary stories and ranking picked the same answer
twice in every pair. It fits practice examples without reliably using
the changed fact in a new setting.

Keep this loss experimental. The [saved results](../results/story_response.json)
cover one small checkpoint and one practice order. They do not establish
whether a larger model would benefit. The report keeps the overall
fixed scores and the task breakdown for practice and new names. The
commands in the model guide also save the fixed wording and delay groups.

## Before committing a large compute budget

1. Check the actual corpus, its source permissions, split boundaries,
   benchmark overlaps and final token counts. The local samples only
   exercise the data path.
2. Repeat the one-batch check on the intended GPU. Then run a small
   recovery pilot with the intended precision, optimizer and sequence
   length. Measure peak memory after both optimizers allocate state,
   throughput and the time to save and reload a checkpoint.
3. Compare multiple seeds on the same held-out documents. Include
   changed facts, different wording and free continuations. When the
   tokenizers differ, compare bits per character on the same raw text
   instead of comparing per-token losses directly.
