# One architecture and separate model families

The Haru decoder is shared by two independent projects in this repository.
See [the latest local checks](dense_checks.md) for measured results and
the checks that still need the intended training hardware.
The [Korean writing guide](story_writer.md) covers the optional word
pointer, two writing plans, an ending judge and the limits of the
controlled experiments. The default dense model does not load these heads.

| Profile | Model | Data | Planned release folder |
| --- | --- | --- | --- |
| haru | Haru-20M-v4 | Korean children's stories | Haru-20M-v4 |
| sora | Sora-20M-v1 | General English | Sora-20M-v1 |
| haru_large | haru_large | Korean story size study | None |
| sora-100m | Sora-100M-study | English size study | None |
| scale-100m | Unnamed size study | Undecided | None |

Haru has 19,358,528 dense parameters and must stay below 20 million,
including the optional reviewer. Use `haru_large` for the 100M study.
The historical `haru-100m` key remains readable. Older checkpoints
still require their original product name and matching dimensions.
Both small models use the same dimensions in `configs/architecture/20m.toml`.
Keep separate tokenizer files, weights, data manifests, evaluation results
and model cards. The original Korean releases and the English pilot stay
under their historical names on disk. No weights are shared between languages.
Use separate model repositories when publishing. Nothing is published by these commands.

Run `python -m haru.profiles haru`, `python -m haru.profiles sora` or
`python -m haru.profiles scale-100m` to count parameters without allocating
weights. The 100M configuration is a size estimate. It does not approve a
training run or establish that the design scales. The historical experiments
still enforce their original limit of fewer than 20 million parameters.

Add `--reasoning` to include the optional reviewer in the estimate.
The larger study uses 14 blocks of width 768, a feed-forward width of
1,984 and a vocabulary of 16,384. The dense version has 98,752,000
parameters. A 256-wide reviewer brings the total to 99,711,105.
The generic `scale-100m` profile is for sizing and synthetic checks only. It has no dataset,
trained tokenizer or weights. Its vocabulary and widths require a new
training run. Small checkpoint tensors cannot be loaded directly.

The named `haru_large` and `sora-100m` studies use the same larger dimensions
and separate data identities. Each needs a fresh 16,384-entry tokenizer.
The commands below only prepare and check small samples. They leave the
8,192-entry pilot tokenizers and all existing weights untouched. The
maximum context is 2,048 tokens. Choose the row length for the documents
you actually have. A short-row check does not train long-context behavior.

```sh
python -m haru.prepare_stories --profile haru-100m --length 256 --balance-tails --output runs/haru-100m-sample
python -m checks.pilot_data --profile haru-100m --data runs/haru-100m-sample
python -m haru.v4_corpus fineweb.parquet --profile sora-100m --exclude runs/exclude --length 512 --keep-endings --limit 1024 --output runs/sora-100m-sample
python -m checks.pilot_data --profile sora-100m --data runs/sora-100m-sample
```

## Prepare independent pilot samples

See the [Korean source comparison](korean_results.md) for the separate
five-source audit, corrected rule candidates and vocabulary tradeoffs.
The [reproduction commands](korean_sources.md) leave the original
story-only files and tokenizer unchanged.

Before selecting a sample, inspect all local story training and validation
records. This command reads the JSONL sources and leaves the test set
closed. It does not fit a tokenizer or start a training run.

```sh
python -m checks.story_source --source packed/haru-v3 --output runs/story-source.json
```

The scan checks the source and split labels, reserved tokens, empty
documents and complete evaluation prompts. It compares NFC text without
whitespace. In validation, `repeated_validation` counts later copies of
an earlier validation story. In training it counts records that match
any validation story. Only validation fingerprints stay in memory.
This check does not count duplicates within training or verify licenses.
The prompt index skips characters that cannot start a prompt. It still
checks complete strings at each possible start, including overlapping
matches and prompts that share the same first eight characters.

The [local source audit](../results/story_source.json) covered 1,983,123
training records and 10,103 validation records. None contained a full
match to any of 357 normalized evaluation prompts. No validation story
repeated within validation or appeared in training under this comparison.
The recorded SHA-256 digests identify the two exact input files.

### Pack the full source with an existing tokenizer

The following command keeps the 100M pilot vocabulary fixed. It reads
the full local source in batches of 256 documents and checks the input
hashes and record counts against the audit. It does not fit any weights.

```sh
python -m haru.pack_stories --profile haru-100m --pilot runs/haru-100m-sample --audit results/story_source.json --length 256 --output runs/haru-100m-stories
python -m checks.pilot_data --profile haru-100m --data runs/haru-100m-stories
```

A temporary SQLite index stores document fingerprints on disk. As in
the pilot, the writer collapses whitespace for deduplication and gives
validation priority. It preserves original internal spacing in the
encoded text. Each row contains one input token followed by up to 256
targets. The writer balances short tails and includes EOS. It publishes
the directory only after both files pass the source checks. Allow space
for the index and both output files. Reusing a pilot vocabulary does
not establish that it is the best vocabulary for this corpus.
Even a line ending change invalidates the recorded file hash. Repeat
the source audit if either file changes. An existing output directory
is never replaced.

To estimate padding work, use the same update size, microbatch and
seed as the proposed run. This example counts all complete training
updates and all validation rows. It leaves the packed files untouched.

```sh
python -m checks.story_positions --profile haru-100m --data runs/haru-100m-stories --batch 16 --micro 4 --seed 1337 --output runs/story-positions.json
```

The report compares fixed row width with sorting within each training
update and trimming validation in its original order. It includes
unused rows at the end of the shuffled training order. These are
decoder positions, not measured time, memory or floating-point operations.

For the named studies, use the same profile key when preparing data,
running `haru.v4_pilot`, generating with `haru.inference`, and checking
Korean stories with `checks.story_quality`. The training and comparison
commands read the parameter limit from that profile. An unnamed model
still has the original 20M limit. The larger profiles use only the dense
path. The optional review weights are tied to specific smaller models.
No study weights are released.

Run these commands from the repository root. Use fresh output folders.
The story command reads only story.train.jsonl and story.val.jsonl from
packed/haru-v3. It keeps validation examples out of tokenizer fitting and
removes exact matches after whitespace normalization. It leaves the test
split and the original 12K tokenizer untouched. Stories use 128 predictions
per row, keep a final EOS target and pad short rows on the right. Training
and validation ignore padding. Token counts include only real targets.
The original English comparison still uses complete 256-token windows.

For a fresh English pilot, add `--keep-endings` to `haru.v4_corpus`.
This keeps short documents, balances the final two rows and includes
one EOS target per document. The tokenizer reserves zero for padding.
The data builder counts real targets toward the budget, finishing the
current batch of documents before stopping. It records the actual counts
by source and split. Leave this option off to reproduce the older files.
The utilization report still shows how much a full-window policy
would discard, even when the stored data keeps every ending.
For a small token budget, the tokenizer sample may include more accepted
documents than the writer needs. The replay uses the number of documents
actually written to both splits. Check `train.tokens` against `target`
because the input can also run out before reaching the requested budget.

```sh
python -m haru.v4_corpus fineweb.parquet --exclude runs/exclude --output runs/sora-endings --keep-endings --limit 1024 --tokens 1000000
python -m checks.pilot_data --profile sora --data runs/sora-endings
```

Use `--profile sora --microbatch 2` with the new files. The trainer trims
padding within each group and uses the same real-target count across
the update. Do not use older fixed-window experiments that assume all
positions have targets with these padded files.

For a new story sample, use `--balance-tails` to share the final two
rows evenly. At length 128 a story with 129 text tokens then has 65 and
64 targets. The original split has 128 and one, leaving EOS with one
token of context. Both choices predict each transition exactly once.
Earlier rows stay unchanged. The new boundary changes the available
context, so use the same prepared files for every model in a comparison.
Keep the original files when reproducing a previous run.
The data check follows each unfinished story across the row boundary.
It accepts a shorter intermediate row only for a balanced ending with
the same boundary token and an EOS in the final row.

```sh
python -m haru.prepare_stories --balance-tails --output runs/haru-v4-balanced
python -m checks.pilot_data --profile haru --data runs/haru-v4-balanced
```

```sh
python -m haru.prepare_stories --output runs/haru-v4-data
python -m haru.v4_pilot --profile haru --data runs/haru-v4-data --output runs/haru-story-pilot --muon-lr 0.01
python -m haru.v4_pilot --profile sora --data runs/haru4-data/clean --output runs/sora-pilot --muon-lr 0.01
```

For new English data use the [filtered sample instructions](../V4.md#filter-the-larger-research-sample).
Each named training run checks the data profile and all three file hashes.
Only the original filtered Sora pilot is recognized by hashes without a
profile label. New weights store the model identity in the checkpoint.
The commands above are short pilot examples. No full training run is scheduled.

The [additional Sora sample](extra_data.md) uses the same tokenizer.
We verified the loader for `--profile sora --data runs/sora-extra`.
This sample has its own split and file hashes. Keep the original
data directory for earlier checkpoints and the two separate
validation sources for the [overfitting check](generalization.md).

For padded Haru stories, add `--batch 16 --story-microbatch 4` to
`haru.v4_pilot` to sort each update by length. The four smaller passes
share one real-token denominator and one optimizer step. Keep the
microbatch size unchanged when resuming. Omit the flag for the original
fixed-width path. See the [batching study](pilot_trials.md#haru-story-padding).

## Check the prepared data

Run these read-only checks before choosing a training budget.

```sh
python -m checks.pilot_data --profile haru --data runs/haru-v4-data
python -m checks.pilot_data --profile sora --data runs/haru4-data/clean
```

The check verifies file hashes, tokenizer size, token IDs, padding and
target counts. It shares the profile checks used by the trainer.
Both Haru sizes require an explicit pad ID of zero. A missing pad ID
would cause the loss to count padding as text, even if every binary
file still has its original hash. The vocabulary and row length must
also fit the selected profile. The check keeps one copy of each distinct validation row in
memory and scans training rows in groups of 4,096. The overlap count
includes each matching validation row once, even when the same row
appears many times in training. A short ending may occur in unrelated
stories. Inspect the length and target count before drawing conclusions.
This check cannot find paraphrases, partial overlaps or benchmark leaks.

## Reduce memory use during dense training

Start with `--microbatch` to process fewer rows at once. For example,
`--batch 5 --microbatch 2` makes three passes over 2, 2 and 1 rows.
All five rows contribute to one optimizer step. Sora weights each group
by its share of the batch. Haru sorts stories by length, trims padding
and divides by the total number of real targets in the update. The older
`--story-microbatch` flag still works for Haru. Choose one flag and keep
the size fixed when you resume. Validation also uses the smaller groups.

Use `--loss-chunk 128` with a dense pilot to project at most 128 real
targets at a time. During backward, PyTorch recomputes each projection
and its cross-entropy. The tied embedding still receives input and output
gradients. This trades compute for smaller vocabulary tensors. It does
not cap the memory of attention, optimizer state or gradients. The default
of zero keeps the original loss path. Keep the setting fixed on resume.
It works with sorted story microbatches.

Use `--checkpoint-blocks` if the attention and feed-forward activations
still take too much memory. The trainer saves the input to each dense
block and runs that block again during backward. This costs extra time.
The option is independent of `--loss-chunk` and does not change inference
or the weight format. Use the same options after a restart. The resume
check rejects a change in either setting.

Activation checkpointing controls memory use inside one training step.
Use `--checkpoint-every` separately to write recovery files to disk.

Before resuming, the trainer checks that the saved update and elapsed
time match the last validation entry. Earlier entries must be in order
and their losses must be finite. A dense run also checks parameter
order, buffer shapes and types, and every Adam step. Missing moments
can otherwise reset part of the optimizer without a warning. If a check
fails, keep the file for inspection and use an intact recovery copy.

The trainer checks both learning rates before creating the output folder.
It stops if the initial validation loss or the combined gradient norm is
not finite. The gradient check runs after unscaling and before either
optimizer changes any weight. If a step fails, inspect the input and
precision settings before restarting from the last good recovery file.
Use a new output folder when changing the learning rates.

## Verify recovery in separate processes

```sh
python -m haru.pilot_restart --profile haru-100m --small --data runs/haru-100m-sample --output runs/haru-100m-restart --device cpu
```

This short experiment updates two disposable models starting from
the same seed. Each gets two batches of two rows. One runs straight
through. The other saves both optimizer states after one update and
resumes in a fresh process. It uses block recomputation, one row per
backward pass and a loss chunk of 64. The audit checks all final
tensors, target counts and losses for exact equality. It records
checkpoint bytes and wall time including process startup. Use a fresh
folder with space for both final checkpoints and one training state.
On CUDA the audit lists peak allocated bytes for each process, including
the interrupted process after its optimizer update. CPU runs report
`null` for each peak. PyTorch allocated memory excludes unused cached
blocks and other processes. Throughput counts real targets over the
training time of each path. It excludes checkpoint writes and evaluation.
Timing and memory do not enter the equality check.
The historical Sora command still runs eight steps unless passed
`--small`. Other named profiles use the short check by default.

## Compare validation losses

For padded stories, `haru.v4_compare` now excludes pad targets and weights
window NLL and paired NLL differences by the real target count. The
fraction of improved windows still counts each window once. Recompute
old padded comparisons before using them. Unpadded pilots keep every
target, including token ID zero.

## Check a batch without updating the model

CPU pilots keep the math attention kernel by default. On a PyTorch
build that supports fused CPU attention with grouped heads, use
`--device cpu --backend cpu-flash` for a separate check. It selects
PyTorch's CPU flash kernel explicitly and records the choice in the
checkpoint identity. Do not change kernels when resuming. A build
without this kernel will fail instead of silently using math attention.
The CUDA option remains `--backend flash`.

### Exercise the full context

```sh
python -m checks.korean_context --profile haru-100m --pilot runs/haru-100m-sample --device cpu --backend cpu-flash --output runs/korean-context.json
```

This diagnostic reads two long Korean textbook records with the
frozen pilot tokenizer. One validation document supplies the initial
loss. A different training prefix supplies a full backward pass.
Each row uses 2,049 contiguous tokens for 2,048 predictions at the
100M size. No passages are joined and no stop token is inserted at
the cut. Temporary inputs are discarded. Only record hashes, line
numbers and model checks are saved. No optimizer step is taken.
This checks the computation at full width and does not measure whether
the model can remember a fact from a long passage.

### Check padded pilot batches

For padded data, also run a second check with `--check-longest`.
Sorting microbatches by length can make a random check much cheaper
than a batch of long stories. The second check picks the longest real
training rows and breaks ties by source order. It records the row
indices and target lengths. Validation still uses the same prefix.
The option requires `--check-only` and cannot change a training run.
It measures the longest rows present in the data, which can be shorter
than the decoder context. It does not allocate optimizer moments.

With right-padded inputs, `--trim-validation` removes padding shared by
every row of a validation group. It keeps the original row order, rounds
the width up to a multiple of eight where possible and keeps the loss
weighted by real targets. It also applies to monitored training samples.
The model sees the same real prefixes. Floating-point rounding can
change with tensor shape, so keep this option fixed on resume.

Use `--check-only` with the same data and memory settings you plan to
use in a pilot. It checks that the planned rows fit in one shuffled
pass. It runs validation on at most one batch, computes gradients on
the first shuffled training batch and stops before either optimizer
steps. The output folder is only a name for the planned run. The check
does not create it or write any weights.

```sh
python -m haru.v4_pilot --check-only --profile haru-100m --data runs/haru-100m-sample --output runs/haru-100m-plan --device cpu --batch 2 --microbatch 1 --loss-chunk 64 --checkpoint-blocks --muon-lr 0.01
python -m haru.v4_pilot --check-only --profile sora-100m --data runs/sora-100m-sample --output runs/sora-100m-plan --device cpu --batch 2 --microbatch 1 --loss-chunk 64 --checkpoint-blocks --muon-lr 0.01
```

Check the reported target count, loss and gradient norm. A missing
gradient, zero gradient norm or non-finite value stops the check.
On CUDA the report includes peak allocated bytes through gradient
clipping. This excludes optimizer state and later steps. Leave room
for both and test recovery on the intended hardware before a large run.

## Choose a learning rate schedule

By default, the pilot increases the learning rates during warmup and
then holds them constant. For an experiment with a longer schedule, add
`--cosine-end 0.1`. Both rates reach their peak on the final warmup
update and follow a cosine curve down to 10% of the peak on the last
update. With peaks of 0.0008 for AdamW and 0.01 for Muon, the final
rates are 0.00008 and 0.001. This example has no measured quality
advantage. Compare it with a constant schedule at the same token budget.

Set `--updates` to the total planned updates, including warmup. Use
`--stop-after` for an early stop and keep the total, warmup and final
fraction unchanged when resuming. A single AdamW rate switch and cosine
decay cannot be combined.

## Dense generation

Plain dense generation in `haru.inference` caches native GQA keys and values
by default. Pass `--no-cache` for the full-prefix reference. Each request
owns its cache. The first cropped window and all later windows use full
recomputation so the discarded prefix cannot affect retained states.
Experimental reviewers keep their existing paths. For a Python caller,
use `cache = model.eval().new_cache()` and `cache.step(ids)` with only new,
unpadded tokens in each call. Keep the batch order, weights, device and
precision fixed. Each call returns the final next-token logits.

For a short request, use `model.eval().new_cache(capacity=n)` to
reserve just the positions you will feed to the decoder. Without a
capacity, the cache still reserves the full context. Plain generation
and both story generators now reserve the prompt length plus the
output budget minus one, capped at the context length. The last
generated token needs no further input position. A direct append past
the reservation fails before any existing key or value can change.

For several continuations from one prompt, first call `cache.step`
with one row. Then call `cache.branch(count)` once before appending
different tokens. The cache copies the populated prefix into separate
slots. Subsequent calls take one row per continuation. The old and new
buffers coexist during the copy. Both story generators use this path
to avoid running the same prompt through every layer for each candidate.

Run `python -m checks.cache_branches --output runs/cache-branches.json`
to compare the two paths on both Korean sizes. The replay feeds the
same four fixed continuations to both paths. It checks the complete
logit vector at the prompt boundary and after every appended token.
It reports tensor storage in bytes, excluding weights, activations and
temporary buffers. This is a correctness and allocation check.

## Small Korean pilot and synthetic scale check

The CPU pilot below used 20,132 real training targets in one seed. The
16 progress windows went from 9.10676 to 6.74232 NLL. On 64 separate
validation windows (6,633 targets), update 24 scored 7.12154 and update
48 scored 6.75682. The run checks optimization and checkpoint handling.
It cannot establish story quality or predict gains at larger scales.

```sh
python -m haru.v4_pilot --profile haru --data runs/haru-v4-data --output runs/haru-dense-scale-check-48 --device cpu --batch 4 --story-microbatch 2 --loss-chunk 128 --updates 48 --warmup 8 --eval-rows 16 --checkpoint-every 24 --monitor-train-rows 8 --muon-lr 0.01 --seed 1337
python -m haru.v4_compare --data runs/haru-v4-data --device cpu --batch 4 --offset 16 --limit 64 --output runs/haru-dense-scale-check-48/heldout24.json runs/haru-dense-scale-check-48
python -m haru.v4_compare --data runs/haru-v4-data --device cpu --batch 4 --offset 16 --limit 64 --final --output runs/haru-dense-scale-check-48/heldout48.json runs/haru-dense-scale-check-48
python -m checks.dense_scale haru --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json
python -m checks.dense_scale scale-100m
```

The check replays synthetic token IDs with one 128-token prefill and
15 additional predictions. Times include prefill and use the median
of three runs after warmup on two CPU threads in FP32 (PyTorch 2.12.1).
Both models agreed on all 16 top choices. The largest absolute logit
difference was below 0.000006, including a separate check at the last
supported position. Both passed a 32-token backward pass with finite
gradients. No optimizer step was taken on the larger profile.

| Weights | Context tested | Allocated KV, batch 1 | Full prefix | Cached | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Haru 19,358,528, update 48 | 1,024 | 5.5 MiB | 0.936 s | 0.188 s | 4.97× |
| Random 98,752,000 | 2,048 | 56 MiB | 4.028 s | 0.666 s | 6.04× |

These timings describe this CPU and prefix length. Recheck GPU precision,
throughput and peak memory on the intended training hardware. Before a
larger training run, compare matched data and compute budgets across seeds,
including unseen story entities, changed templates and free generation.

## Check Korean story continuity

Use the same fixed prompts when comparing dense Haru checkpoints.

```sh
python -m checks.story_quality --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --output runs/haru-dense-scale-check-48/story-quality.json
```

The check changes a color, who holds an object, or whether a door is
open. It uses two wordings and repeats each test with a short unrelated
event between the fact and the question. It compares mean log probability
per answer token. A strict success requires both answers in a pair to
win. Ties fail. The report also counts pairs where the same choice won
twice. The groups overlap, so read the overall count from `all`.

Read the four greedy continuations too. The report counts repeated
four-token sequences only within each new continuation. Check whether
the story still refers to the original object. These examples are a
small diagnostic. They cannot establish generalization to unseen text.

### Measure how much a changed fact moves the scores

To see if the scores moved even when the winner stayed the same, run
the following check with the final model and an optional saved training
state. It also builds a fresh model with the original seed. Use the
original PyTorch version to reproduce the initial weights.

```sh
python -m checks.story_response --base runs/haru-dense-scale-check-48/model.pt --resume runs/haru-dense-scale-check-48/resume.pt --tokenizer runs/haru-v4-data/tokenizer.json --output runs/haru-dense-scale-check-48/response.json
```

For each story, subtract the second answer score from the first.
The midpoint of the two margins measures the preference shared by
both stories. Half their difference measures the response to the fact.
A positive response favors the correct direction. Both answers win
only if the response exceeds the absolute midpoint. The units are
nats per answer token. A small shift can also come from word order
or different lengths. It does not establish understanding.

The `minus_question` control subtracts each candidate's score with
only the final question as context. Each prediction uses its own
story and the question. It never uses the other story's scores.
This changes the midpoint but cannot change the direction of the
response. Keep the original `raw` results as the main measure.

### Train on separate practice pairs

`haru.fact_loss` scores two stories against the same two answers.
The correct choices are on the diagonal. The first loss is the mean
negative log probability of the two correct answers. The second is
the mean of `softplus(wrong - correct)` across the two stories.
It pushes down the competing answer when it beats the correct one.
Each answer score is a mean over its own tokens. The shared scorer
projects only positions that predict answer tokens. Training rejects
cropped stories and tokenizations that merge the two choices.
Use separate practice text and keep the evaluation cases out of training.

```sh
python -m checks.story_practice --base runs/haru-dense-scale-check-48/model.pt --data runs/haru-v4-data --output runs/haru-dense-scale-check-48/practice.json
```

This CPU check starts four copies from the same 20M Korean checkpoint.
The first two see 24 identical batches in the same order. Each batch contains a
color swap, a handoff and a window that changes state or stays as it was.
Only the attention projections for queries, keys, values and gates can
change. One copy learns from correct answers alone. The other adds
four times the ranking loss.

The next two copies predict ordinary story tokens instead of practicing
answer text. They replay the first 24 training rows in the original
shuffled order, one per step. The script checks the order against the
pilot checkpoint and skips padding. Only `replay_ranked` adds the same
ranking loss to this story loss. Compare it with `replay` to isolate
the effect of the ranking task. All four runs use AdamW at 0.0003 with
gradient clipping at 1. The check discards all copies after evaluation.

Read practice scores separately from the 36 pairs with new names and
objects using the same wording. The original 48 pairs test different
wording and include delays. The script checks for shared tokenized
prompts before training. It also measures loss on 16 ordinary validation
rows starting at row 80 or after the pilot's validation rows, whichever
comes later. A higher loss there is a warning about language quality.

### Read Korean story relations one sentence at a time

`haru.architecture.story_memory.StoryMemory` is an experimental reader
for two candidate answers. It reads only the sentences before the final
question. Each sentence supplies character features and four signals.
They record word overlap with the question and the candidate, plus
possible recipient and subject endings on matching words. Two leading
Korean syllables often survive a change of particle. They can also
match unrelated words or miss a short name. Shared answer words are
removed so a common noun cannot count as evidence for both colors.
This is a rough text
feature, and the reader has no list of names or correct answers.

A shared GRU updates one state per candidate. Its output adds a centered
adjustment to the two language model scores. A new reader starts at
zero. It also returns zero if either answer has no matching word in the
story. The reader handles answer selection only. Free generation and
the original decoder weights stay unchanged.

Run the reader trial in a new folder. It trains three readers for
120 steps each on the same 48 color and handoff pairs, plus a copy of
each pair with a delay. The alphabet comes only from practice stories.
Each reader learns to adjust the frozen decoder's mean answer scores.
The trial saves all three readers and reloads each before testing.
The following command uses the first seed without selecting a winner.

```sh
python -m checks.story_memory --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --output runs/story-memory
python -m haru.story_reader --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --reader runs/story-memory/reader-41.pt --prompt "가희는 빨간 가방을 샀어요. 준호는 파란 가방을 샀어요. 가희가 산 것은" --choices "빨간 가방이에요." "파란 가방이에요."
```

The larger score wins. Scores are ranking values, not probabilities.
`transfer` changes names and objects. `fixed` also changes the wording
and includes a door task outside the training set. The `no_query`
control removes the question match from the reader while leaving the
decoder input intact. Compare each task with its own frozen baseline.

### Explore story ideas and compare goals

`haru.story_ideas.propose` samples several continuations in parallel
with a private random generator and a separate end point for each row.
It keeps the original prompt intact. A temperature of 0.85 and a
nucleus probability of 0.9 are starting settings for the experiment.
The usual greedy generation command stays unchanged.

`compare` keeps every attempt, including empty or broken text. It
scores the same continuation tokens under two prompts that differ
in their goal. One choice maximizes mean log probability. The other
maximizes the difference between the intended and alternate goal.
Both selectors skip empty text and Unicode replacement characters.
Neither rule checks whether a sentence makes sense. A positive margin
can reflect a repeated word. Judge usefulness, fact preservation and
originality separately before reporting creative success.

```sh
python -m checks.story_ideas --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --reader runs/story-memory/reader-41.pt --output runs/story-ideas.json
```

The check swaps who receives a box. It asks the reader once per
handoff, then puts the predicted name into both goal prompts. It never
corrects a wrong guess. The name is supplied to the generator, so this
part does not test spontaneous recall during writing. The story asks
for a way to carry buttons or to hide a puppeteer's hands. Each goal
gets four attempts of up to 32 tokens with no example, a familiar use,
or several possible uses. The random seed is shared across example
conditions for a given handoff and goal. The examples also change the
prompt length. This small comparison cannot establish a causal effect
of examples or measure human creativity.

The idea check tracks incomplete UTF-8 characters for each candidate.
It keeps multi-token Korean characters available, rejects illegal next
bytes and reserves enough steps to finish the last character. EOS is
available only between characters. This uses the pilot's byte-level
tokenizer and all 256 fallback bytes. Add `--unrestricted-bytes` to
repeat the original control. Both runs use the original decoder scores
when comparing completed candidates.

## Optional reasoning

For a completed Korean run, see the [local prompt comparison](prompt_comparison.md).
An ordinary export has no review weights. Positive effort requires a
separate reviewer tied to that exact base checkpoint and tokenizer.

Both 20M profiles keep all 11 dense blocks. The optional module adds
241,985 weights for a total of 19,600,513. One set of weights supports
all five budgets. The budget counts extra passes before the last two blocks.

| Effort | none | low | medium | high | xhigh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extra passes | 0 | 1 | 2 | 4 | 8 |

- `none` calls the original decoder directly.
- `loop` reuses block 9 with a learned vector for each pass.
- `hunsu` gives an independent 128-wide causal block the same input
  as block 9. It can revisit its opinion using the original evidence.
- `hybrid` compares the repeated block and the independent opinion.

A gate compares the proposals at each token. The correction is bounded
by a quarter of the current state's RMS per coordinate. Only the final
state goes through the last two blocks during normal inference.
With adaptive stopping, a gate probability at or below 0.5 freezes
that position. The batch can exit once every position has stopped.
The implementation still computes complete windows while any token
is active. More passes alone do not establish better reasoning.

For a separate Sora experiment, use a [link reader](links.md#generate-one-answer)
with `--links`. The same five budgets limit how many links it can follow
in the prompt. It reads token IDs and compares the completed answer
with the dense draft. It runs independently of the block 9 reviewer.
See the [paired questions and public results](link_results.md) for
the limits of this approach.

Use [context review](context_review.md#try-it-on-a-sora-prompt) to
suggest a word from an earlier part of an English prompt. With
`--context-head`, effort controls how far back to search. Sora still
runs the dense decoder once. The [validation results](context_results.md)
include both next-token prediction and repetition in generated text.

With [a separate final block](peer.md#generate-with-the-peer), Sora
can suggest a word that never appeared in the prefix. Use `--peer`
with its training folder. The effort setting controls passes through
the narrower block. The decision can keep the original draft at each
position. See [the two-seed results](peer_results.md) before enabling it.
For [optional depth routing](peer_route.md#generate-with-a-depth-ceiling),
add `--peer-router` with a matching router directory. The selected
effort becomes a ceiling and the model can skip the peer entirely.

The [joint peer training experiment](peer_training.md) uses a fresh
model and fits rules that decide whether to run another pass. Its
[generation command](peer_training.md#inspect-a-calibrated-scratch-checkpoint)
loads the new dense weights, peer and stopping rules together. This
experiment has its own checkpoint format.

The [candidate experiment](candidate_review.md) uses the frozen
11-block Sora pilot. A small network adjusts the scores of 16 tokens.
A separate network predicts whether the current top choice is wrong.
The optional grouped policy keeps the original probability assigned
to new tokens and repeated tokens separately. All versions use one
dense pass. See the [measurements](candidate_results.md) for the
tradeoff between these two groups.

The [value decoder](value_review.md#generate-with-a-fitted-rule)
adds four decisions to the combined candidate head. Its five effort
settings control how many times the small reviewer can update the
scores of the same 16 guesses. It uses 19,359,882 parameters with
the Sora pilot. The [public question results](value_results.md)
support keeping review off by default.

The [shortlist trial](width_review.md) compares 16 and 32 final
guesses. A [separate pair network](duel.md#generate-with-a-fitted-head)
can change the odds of the leading two guesses alone or together
with the wide reviewer. The [pair results](duel_results.md) show
why both options remain experimental.

## Fit the optional module

Use a completed dense pilot and its original sample. For example, the
first English seed has unused rows after its original training shuffle.

```sh
python -m haru.train_reasoning --profile sora --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/sora-review --updates 12 --batch 1
```

Each 12-update cycle visits all three paths at all four positive budgets.
The trainer checks the original shuffle and skips all reserved rows. It
stops if the remaining sample is too small. The dense decoder stays frozen.
The default device is CPU. Use `--device cuda` for mixed precision and
automatic PyTorch attention kernel selection on a compatible GPU.

For each real target, the trainer compares the last ungated proposal with
the state before that pass. A gain in log probability raises the gate target
through sigmoid(40 × gain). The loss adds the final cross-entropy, 0.25 times
the proposal cross-entropy and 0.05 times the gate loss. The next token is
only used for supervision. The saved review.pt contains the extra weights
and identifies the exact base checkpoint and tokenizer by SHA-256.
One cycle is a smoke test. It cannot establish a quality improvement.

## Generate a short continuation

```sh
python -m haru.inference --profile sora --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --review runs/sora-review/review.pt --prompt "The door opened" --effort medium --path hybrid
python -m haru.inference --profile haru --base runs/haru-story-pilot/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --prompt "어느 날 아기 토끼가" --effort none
```

Use a Korean prompt with the story checkpoint. A positive effort requires
trained review weights for that exact base. Add `--adaptive` to let the
gate stop early. Without extra flags the CLI uses the dense path and
generates up to 32 new tokens greedily. Each step recomputes the current
context and projects only the last position into the vocabulary.
There is no incremental KV cache in this pilot.

Generation on CUDA uses BF16 on Ampere and newer GPUs and FP16 on
older GPUs. PyTorch SDPA chooses a supported attention kernel, including
Flash Attention when available. CPU generation and the diagnostic
evaluation commands keep full precision.

## Compare budgets

```sh
python -m haru.eval_reasoning --profile sora --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --review runs/sora-review/review.pt --output runs/sora-review/validation.json
```

Each variant scores the same 16 validation rows by default. Negative
delta_nll means lower average negative log likelihood than the dense run.
Fixes and regressions count changes in top-1 correctness. The Sora profile
also tests 16 prompt pairs per category across five English tasks. A strict
success requires both answers in a pair to be right when a fact changes.
The Haru profile skips these English questions. These small diagnostics
do not measure leaderboard rank.

## Check Sora with the evaluation harness

The [English evaluation harness](../V4.md) accepts the same review
options as generation. For a small integration check, run the command
below in the evaluation environment. Use a separate output file for
each variant. Remove the sample limit for a full task evaluation.

```sh
python -m haru.v4_eval --model runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --review runs/sora-review/review.pt --effort medium --path hybrid --tasks arc_easy --limit 8 --output runs/sora-review/arc-check.json
```

The harness uses the shared `score_answers` function in
`haru/answer_scores.py`. It sorts prompt and answer pairs by total length
for batching and restores the original order before returning scores.
Only answer tokens contribute to the sum. The harness records the review file hash,
path, effort and adaptive setting when a review module is supplied.
