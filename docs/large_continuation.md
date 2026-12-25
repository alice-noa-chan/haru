# Continue Haru Large to three story epochs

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
weights and cannot be used with the continuation.
