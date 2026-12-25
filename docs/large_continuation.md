# Continue Haru Large to three story epochs

## Results

The last step won selection on the 1,024 development stories. The
[epoch results](../results/haru_large_epochs.json) also cover 9,078
reserved stories with 927,485 prediction targets. Each row uses the
same tokenizer and split. Lower loss and perplexity are better.

| Completed passes | Cumulative targets | Selection NLL | Reserved NLL | Reserved perplexity | Correct fact pairs | Object mentions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 202,230,304 | 1.7204 | 1.9024 | 6.7021 | 2/48 | 3/24 |
| 2 | 404,460,612 | 1.7434 | 1.9257 | 6.8602 | 0/48 | 1/24 |
| 3 | 606,690,916 | 1.6372 | 1.8116 | 6.1200 | 2/48 | 1/24 |

The final model reduced reserved perplexity by 8.7% from the parent.
The second epoch ended halfway through the new learning rate schedule.
Its score cannot tell us how a run scheduled to stop at two epochs
would have performed.

On the [shared family passages](haru_family.md), story bits per character
went from 0.8922 to 0.9046 to 0.8556. The final checkpoint improved
429 of 512 passages over the original. Its paired mean difference was
−0.0366 bits per character, with a 95% bootstrap interval of −0.0400
to −0.0331. Textbook loss rose from 5.7462 to 5.8470 across 128 passages.
These checks support the story use case. They give little reason to
expect a general language model from repeating the same story data.

The model has 98,761,216 parameters, including 9,216 in the new gate.
Disabling just the trained correction at inference raised reserved NLL
from 1.811556 to 1.811579. This small change gives little evidence
that the correction explains the overall improvement. Both the training
budget and the optimizer schedule changed alongside the architecture.

The fact check ranks two possible answers after each of two versions
of a story. The object check generates free text with greedy decoding
and no reviewer. No checkpoint gave both correct objects in any of the
12 swapped pairs. In the river prompt the final model described a bird
and a gift but never explained how the gift crossed the river. Better
next-token prediction leaves room for work on plot consistency.

One RTX 5090 ran 61,968 additional updates in 4,462 training seconds,
averaging 90,654 non-padding targets per second. These figures exclude
evaluation, checkpoint writes and transfers.

## Training setup

The first Large run completed one pass with 202,230,304 targets. Its 2.05
targets per parameter describe the training budget. They do not count passes.

The continuation uses the final weights at update 30,984. The original
optimizer checkpoint ends at update 30,000, so the new run starts fresh
Muon and AdamW optimizers. It adds a zero-initialized channel correction
to the final attention gate. Both the backbone and the gate train together.
The starting validation loss remains eligible for best checkpoint selection.

Each new pass uses a separate shuffle. Drop the incomplete batch in each pass
and validate at the boundary. The continuation has its own output directory.
Its recovery checkpoints include optimizer states, the parent digest and a
hash of both shuffled orders. The original one-pass pilot keeps its limit.

## Check the budget and start the run

Run `python -m checks.continue_large` from the repository root to check the
screened pack, questions, parent weights and exact target counts. This is
read-only. The default output is `runs/haru_large-epoch3`. Use a new output
path for a new experiment. Add `--execute` on a BF16 CUDA machine to test
the longest batch and start training. Use `--execute --resume` only for
an interrupted continuation with its own recovery checkpoint.

The two added passes use seeds 1338 and 1339, 30,984 updates each and 64
windows per update. The continuation predicts 404,460,612 additional targets.
The cumulative count of 606,690,916 includes repeated text. These examples
do not add any new domains to the original story pack.

Warm up for 620 updates to 0.00024 for AdamW and 0.003 for Muon. Decay
both rates to one tenth of the peak by the end of the third epoch.
The smaller peaks are a conservative starting point for warm starting.
Every 2,000 steps and at the epoch boundary, check the same 1,024
validation examples, 256 training examples, 48 paired facts and four
story beginnings. The best weights use validation loss alone. The final
weights are stored separately. The step numbers count only new updates.

Use `python -m checks.release_validation haru_large --continuation` on the
training GPU after the run. It checks the identity and gate layout before
recomputing the selected loss and evaluating 9,078 reserved stories. The
original validation file stays in its original folder.

The boundary snapshot `epoch2.pt` stores only the model and its identity.
When that file is present, validation also scores the exact second and
third epoch endpoints on the same reserved rows, after checkpoint selection.
The last check disables the final channel correction in the trained model.
It measures sensitivity to that correction at inference. A separate run
trained without the correction would be needed to isolate its effect
during training.

Use `python -m checks.haru_family haru_large_epoch3` for the same 512
story and 128 textbook passages as the earlier family comparison.
Run `python -m checks.prompt_compare --models haru_large haru_large_epoch3 --efforts none --probe`
to compare greedy outputs and the 24 object prompts. These two commands
use the validation winner. The original reviewer belongs to different
weights and cannot be used with the continuation. Fit a matching reviewer
on the same 480 windows as the original reviewer with the following command.
The parent digest, training data and original shuffle are checked before
sampling. The new reviewer remains bound to the continued weights.

```sh
python -m haru.train_reasoning --profile haru_large --base runs/haru_large-epoch3/best.pt --data runs/haru-screened --output runs/prompt-review/haru_large_epoch3 --updates 120 --batch 4 --seed 42 --replay-train --replay-parent runs/haru_large-main/best.pt
python -m checks.prompt_compare --models haru_large_epoch3 --efforts none low medium high xhigh --probe --output runs/prompt-review/epoch3.json
```
