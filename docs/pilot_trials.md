# Pretraining experiments for Sora and Haru

These local trials use the two existing eleven-muon checkpoints. No trial
starts a full training run. The earlier [pilot results](../V4.md) give the
reference scores. The evaluation questions stay outside training.
See the [results and decisions](pilot_results.md) for the measured effects.

## Domain mix

Run this command for base seeds 1337 and 1338 in separate folders.

```sh
python -m haru.mix_trial --data runs/haru4-data/clean --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --output runs/mix-1337
```

Both arms restart the same last two decoder blocks and AdamW state.
All other weights stay fixed. The uniform arm uses 96 unused shuffled
windows after skipping the 120 review windows. The enriched arm replaces
one in four windows with science text and another one in four with
procedural text. Each group requires three distinct cue words. The groups
are rough proxies and may contain unrelated prose. No benchmark text
determines a window's score.

Both arms use 48 updates of two rows at learning rate 0.00008.
The evaluation uses the same 32 windows per group for both seeds.
A negative paired delta means lower loss. The standard error describes
variation across windows. Rows may come from the same document.
Prefer enrichment only if both proxy groups improve across seeds
without a consistent increase in random validation loss.

## Counterfactual binding

Each group describes two people visiting two places. Ask about each
person, exchange the places and ask again. The four correct responses
follow the order A, B, B, A. Always choosing the first mention can score
half of the questions and zero complete groups. Report complete groups
and the two subject positions separately.

Use different names and places for training and evaluation. Test the
same held-out assignments with familiar wording, new wording, a third
person and a question before the facts. Each candidate is one token in
the verified Sora tokenizer. These controlled tasks measure retrieval
from the prompt. They cannot establish general reasoning ability.
Sample each ordered name pair and unordered place pair combination
without replacement. The same assignment occurs once per wording.

## Recurrent recall head

The experimental head receives the frozen dense decoder's normalized
states. A query attends to earlier tokens and the current token. The next
pass revises that query from the previous read while keeping the same
keys. The linked variant also checks whether any of the last six query
tokens appeared within six positions before a possible source. The
unlinked control uses only learned projections.

The head adds at most eight logit units in total to tokens in the
visible prefix. Repeated source tokens share that budget. No answer
list is available to the head. The model cannot use this mechanism
to introduce an unseen token. The five effort levels reuse the same
pass counts as the [original reviewer](models.md#optional-reasoning).
This is a separate experiment on the dense model.

## Compare recall training objectives

```sh
python -m haru.recall_trial --data runs/haru4-data/clean --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --output runs/recall-1337
```

Repeat with seed 1338. Each arm freezes the decoder, caches the hidden
states and uses the same 96 updates over 96 practice groups. Each batch
keeps eight complete groups together. All heads cycle through one, two,
four and eight passes. Compare medium effort first and report all budgets.

| Arm | Training signal |
| --- | --- |
| content | Predict the correct token using learned attention |
| links | Add exact token matches to the attention scores |
| paired | Use links, a margin loss against the swapped answer and 0.1 times token loss |
| protected | Add four times the divergence from the dense model on ordinary English |

The protected arm has an additional 256 training prefixes for retention.
The other arms do not use them. Every arm scores 48 groups per held-out
wording and the same 512 ordinary English prefixes of length 48. Each
prefix supplies one next-token target. Compare complete groups, unrestricted
top-1 answers and ordinary English loss. A gain on familiar wording alone
does not justify enabling a head. Require gains on changed wording and
both question orders without degrading ordinary English on both seeds.

## Transfer to multiple-choice questions

```sh
python -m haru.transfer_probe --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --mix runs/mix-1337 --recall runs/recall-1337 --exclude runs/haru4-data/exclude --output runs/mix-1337/transfer.json
```

Use the same 128 ARC-Easy validation items and 128 PIQA validation items
per base seed. Sample without replacement with seed 182. Compare the
dense model, the two replay arms and protected recall at medium effort.
Compute the sum of answer log probabilities divided by the number of
characters in the answer. Each prefix includes the question and earlier
answer tokens. Tests compare batched and incremental prefix scores.
ARC-Easy validation differs from the official test split. PIQA validation
was also used for the earlier public evaluation. These are development
diagnostics. Never train on these questions or publish the subset as a rank.

## Association follow-up

The first retrieval study failed to solve the changed wording. Test a
second design that looks for local associations at any position in the
visible prefix. Each source has six earlier and three later neighbors.
All positions beyond the current query stay hidden. Features describe
the token's surface form, frequency in training text and repeat count
inside the prefix. A separate abstention slot can keep the draft unchanged
up to a small residual. The total logit increase is bounded by ten.

The experiment compares two and six practice forms at the same example
count and hides the repeat features in a control arm. The original place
tasks are now development data. Reserve three new transfer tasks using
roles and objects, including reversed order and an intervening sentence.
All answer tokens are selected from the visible prefix by the reader.
It receives no list of candidates.

Run `python -m haru.association_trial --data runs/haru4-data/clean --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --output runs/association-1337` and repeat with seed 1338.

Use 192 updates per arm. Two forms and six forms share the same
assignments, targets and batch order. Compare six forms with each of
two controls that turn off repetition counts or the English retention
loss. Keep the same 512 English targets used for the first recall study.
The fixed feature table uses the first 4,096 training rows. Count its
storage separately from learned parameters. The place diagnostics have
already informed this design. The three object tasks provide a new
check of transfer. Report every arm and keep the dense default if
transfer fails on the reversed order or ordinary language degrades.

## Word order and abstention

Run `python -m haru.order_trial --data runs/haru4-data/clean --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --output runs/order-1337` for both base seeds.

Allow six neighbors in each direction within the visible prefix.
The varied arm keeps the original six practice forms. The mixed arm
replaces half the groups with examples in which the place appears
before the name. The crossed diagnostic puts the two directions in a
single paragraph. This wording and its role and object combinations
are separate from practice.

Score each trained reader at its original strength and with a confidence
cutoff. Set the cutoff to the 99th percentile of maximum source weights
on 512 unused training prefixes. Do not use labels or validation scores
to set it. Score ordinary English on the next 512 validation prefixes
after the previous study. A cutoff can reduce false edits while losing
useful answers. Count both effects before considering deployment.

For a separate transfer check run the command below with both seeds.

```sh
python -m haru.order_transfer --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --exclude runs/haru4-data/exclude --reader runs/order-1337/mixed.pt --output runs/order-1337/transfer.json
```

This uses another 128 validation questions per task. It removes the first
sample by row index, then draws without replacement with seed 398. Score
the mixed reader with and without the cutoff on exactly the same questions.
Both use one association read per answer token. Compare each to the dense
checkpoint on this second sample only.

## Negative controls for copying

Run `python -m haru.negative_probe --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --reader runs/order-1337/mixed.pt --output runs/order-1337/negative.json` with each base seed.

Use the same saved mixed reader and cutoff without further training.
In 140 coin questions the original count appears and the new count is
absent. A copy-only bias cannot improve the new count relative to the
original. In 192 object questions insert a sentence about the other
person. Compare the same answers before and after that sentence.
Report both forced choice and the unrestricted top prediction.
These are deliberately short synthetic stress tests.

## Haru story padding

```sh
python -m haru.story_batch_trial --data runs/haru-v4-data --base runs/haru-story-smoke/model.pt --output runs/haru-story-smoke/batching.json
```

Count positions across the entire prepared training sample. Time a
forward and backward pass on the same 16 rows in four microbatches
after warmup. Rotate the order for three rounds. The fixed arm projects
every position. The select arm projects only real target positions.
The sorted arm also orders rows by length within each update and rounds
each microbatch width up to eight. Each loss uses the same denominator
across all four microbatches. Compare the gradient of every weight and
reject relative L2 error above 0.00001. This CPU test has no optimizer
step and cannot measure GPU throughput or story quality.
