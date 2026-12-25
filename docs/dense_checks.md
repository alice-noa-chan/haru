# Checks before a large training run

The dense model completed the local CPU checks. No full training run
started. Both initial 100M gradient checks used random weights and made
zero optimizer updates. A separate Korean recovery test made two updates
per path. Use the [commands in the model guide](models.md) to repeat the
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

## Does a 100M checkpoint restore both optimizers?

The [Korean recovery audit](../results/haru_100m_recovery.json) compares
two consecutive updates with one update followed by a restart in a
new process. Both paths used 392 prediction targets and the CPU settings
above. The restart restored Muon and AdamW from an 840,541,361-byte file.
All 114 final weight tensors matched exactly. The two validation rows
gave the same loss of 9.662321 in both paths. The temporary model files
were removed. This test covers the short CPU schedule. It cannot predict
GPU throughput, memory use or recovery under mixed precision.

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

## Can a separate reader follow who has what?

We froze the same 48-update Korean decoder and trained a
[sentence reader](models.md#read-korean-story-relations-one-sentence-at-a-time)
with 9,344 parameters. It uses Korean word prefixes and possible
particle endings. The three seeds change only the reader's starting
weights. Each reader saw 48 practice pairs and another copy of those
pairs with unrelated events. No reader practiced the door task.

| Reader seed | New names and objects | Fixed colors | Fixed holders | Fixed doors | All fixed | Fixed without question matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No reader | 0/24 | 0/16 | 0/16 | 0/16 | 0/48 | 0/48 |
| 41 | 24/24 | 14/16 | 10/16 | 0/16 | 24/48 | 9/48 |
| 42 | 24/24 | 16/16 | 7/16 | 0/16 | 23/48 | 14/48 |
| 43 | 24/24 | 12/16 | 6/16 | 0/16 | 18/48 | 5/48 |

The new names column covers just the 12 color and 12 handoff pairs
from the earlier transfer check. The final column removes the reader's
question overlap signal at inference. The decoder still sees the whole
question. Scores fell in every run. The [reader results](../results/story_memory.json)
show a gain on these two-choice tasks. The fixed prompts were already
known during development. They cannot replace a fresh evaluation with
unseen authors, multiple transfers and similar names.

## Can the model invent a useful ending?

The [research review](<../reports/아동의 창의성과 이야기 모델.md>) explains why
we tested exploration and selection separately. In the
[box experiment](models.md#explore-story-ideas-and-compare-goals), reader
41 identified the recipient in both directions. We then supplied that
name to the generator. The decoder had to propose how to carry loose
buttons or hide a puppeteer's hands using the box.

| Prompt condition | Attempts per run | Broken text before the UTF-8 check | Broken text after the check |
| --- | ---: | ---: | ---: |
| No example | 16 | 9 | 0 |
| A familiar use | 16 | 8 | 0 |
| Several uses | 16 | 10 | 0 |

The [complete output](../results/story_ideas.json) includes every
attempt and both selectors' choices. All 48 constrained strings were
different. The two selectors picked different endings in 8 of 12
groups. On inspection, none of the 48 constrained endings described
a coherent use of the box that solved the stated problem. This is a
single qualitative review. We did not obtain independent human ratings.
The sample cannot tell us which example condition supports more
creative writing. There was no useful solution for either selector
to find. Check basic goal completion before optimizing for novelty.

## Can a learned writing layer keep the actor and object?

The later [writing experiments](story_writer.md#results-and-limits)
generate the actor without an answer list. The strongest pointer on
the short transfer tests also passed 24 of 32 fixed color and handoff
pairs. The writing check then used 48 demonstrations of eight actions.
All three writer seeds reproduced both actions on eight requests with
new combinations of known objects and goals. Rephrasing the goals
reduced that count to zero or two without retrieval. Changing the
purpose itself exposed a more serious failure. Both systems reused
actions that no longer solved the problem. Treat the results as
evidence about controlled recombination only.

The later [paired goal check](story_purpose.md#results-on-the-frozen-20m-pilot)
holds the topic fixed and reverses the requested outcome. Across three
seeds the adaptive writer with paired labels passed eight of eight
direct pairs and four of eight reworded pairs. The prefix control
declined all five open requests. The default decoder is unchanged.

## Full local Korean story data

The [source scan](../results/story_source.json) covered all training
and validation stories in the local Korean story files. We kept the
16,384-entry tokenizer from the 100M pilot and used a row width of
256. The [packing commands](models.md#pack-the-full-source-with-an-existing-tokenizer)
leave the test split closed. The [data and gradient report](../results/haru_story_corpus.json)
records the source and packed hashes. The packed binary files stay
under `runs/haru-100m-stories` on the local machine.

| Split | Documents | Rows | Prediction targets | EOS targets |
| --- | ---: | ---: | ---: | ---: |
| Training | 1,983,123 | 1,983,125 | 202,247,030 | 1,983,123 |
| Validation | 10,103 | 10,103 | 1,031,763 | 10,103 |

The disk index found no exact duplicates after collapsing whitespace.
No validation row appeared in training. These checks cannot rule out
near duplicates. One pass has about 2.05 training targets per parameter
for the 98,752,000-parameter model. We have no evidence that this amount
of data is sufficient for that model.

### Padding cost

With seed 1337 and updates of 16 rows split into groups of four, five
rows with 524 targets fall outside the last complete update. The count
below uses the same 202,246,506 training targets in both columns.
Validation includes all rows. Training uses the existing length sort
within each update. Validation removes shared right padding without
changing order.

| Pass | Fixed positions | Trimmed positions | Reduction |
| --- | ---: | ---: | ---: |
| Training | 507,678,720 | 219,598,880 | 56.7% |
| Validation | 2,586,368 | 1,189,496 | 54.0% |

These are counts from the row lengths. No full forward pass, runtime
speedup or GPU memory saving was measured.

### One-batch checks on the packed files

```sh
python -m haru.v4_pilot --profile haru-100m --data runs/haru-100m-stories --output runs/unused-100m-orders --check-only --device cpu --batch 2 --updates 2 --microbatch 1 --loss-chunk 64 --checkpoint-blocks --eval-rows 2 --warmup 2 --muon-lr 0.01
```

Repeat with `--check-longest` and separately with `--trim-validation`.
Each command checks only one batch and makes zero optimizer updates.
The random rows had 104 and 112 targets. The longest had 245 and 243.
Both runs produced finite gradients with norms of 38.49 and 28.36.
Trimming the two validation rows changed their mean loss by less than
0.0000005 and left training loss unchanged. These CPU checks used
fresh weights. The longest real rows do not exercise the entire
2,048-token model context.

### Full context on real text

The [full context check](../results/korean_context.json) used the same
100M vocabulary on longer textbook records. Each 2,049-token prefix
supplied 2,048 real prediction targets from a single document. The CPU
flash attention run used one training row, one validation row, block
recomputation and a loss chunk of 64. Every gradient was finite. The
gradient norm was 73.37 before clipping. This run made no optimizer
updates. It tests the maximum input size and leaves long-range recall
unmeasured. See the [command](models.md#exercise-the-full-context).

### Several endings from one prefix

The [cache comparison](../results/cache_branches.json) replayed a
128-token prompt and four different eight-token continuations on
random CPU weights. The original path read 512 prompt positions.
The new path read 128, copied the prefix and reserved only the needed
136 positions per continuation.

| Profile | Original final KV | New final KV | Matching top predictions |
| --- | ---: | ---: | ---: |
| Haru 20M | 22 MiB | 2.92 MiB | 36/36 |
| Haru 100M | 224 MiB | 14.88 MiB | 36/36 |

These numbers count just the final key and value tensors. During
branching the single-prefix buffer briefly coexists with the new
allocation. The full-logit maximum absolute error was below 0.000001
on both profiles. On the [goal order study](goal_order.md) we also
replayed all 48 learned-selector requests on three trained writing
heads. All 192 endings, actor predictions, picks and declines matched
the saved runs. No GPU memory or speedup was measured.

## Before committing a large compute budget

The [follow-up GPU study](scale_results.md) records the matched
controls, measured memory, throughput and recovery results for Haru.
See [the first full run](main_story.md) for the screened schedule.

1. Confirm source permissions and the intended mix and token budget.
   The full local story checks above cover one source and tokenizer.
   Repeat them when adding data or replacing the tokenizer.
2. Repeat the one-batch check on the intended GPU. Then run a small
   recovery pilot with the intended precision, optimizer and sequence
   length. Measure peak memory after both optimizers allocate state,
   throughput and the time to save and reload a checkpoint.
3. Compare multiple seeds on the same held-out documents. Include
   changed facts, different wording and free continuations. When the
   tokenizers differ, compare bits per character on the same raw text
   instead of comparing per-token losses directly.
