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
