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
