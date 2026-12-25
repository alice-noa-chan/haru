# Compare rented GPUs for Haru and haru_large

Run `python -m checks.gpu_speed runs/speed/lengths.json` locally.
This verifies both full training plans and exports lengths only.
Each sample covers 256 batches selected across the distribution
of batch maxima after the production shuffle. No story IDs, text,
trained weights or tokenizer tables are needed on the GPU.

On a single GPU run `python -m checks.gpu_speed lengths.json --output timing.json`.
The benchmark creates random token IDs with the original padding and
a synthetic vocabulary marker. It exercises the normal training loop,
BF16 Flash Attention, Muon, AdamW, validation, checkpoints and writing
probes. Its loss and generated text have no quality interpretation.
Temporary checkpoints disappear at the end of each measurement.

Exclude the first 64 updates and time three more blocks of 64.
Project the mean seconds per update over the exact full step count.
Add the observed first and final overhead once, plus average intermediate
overhead for the remaining checks every 1,000 steps. The estimate excludes
machine provisioning, transfers and recovery after an interruption.
Use the hourly quote including disk and keep bandwidth charges separate.

Run `python -m checks.gpu_cost runs/speed results/gpu_speed.json`
after collecting timings and checking cleanup. The summary omits host
addresses and account details. It verifies the target counts after the
trainer's second shuffle and compares the hashes of the generated rows.
The timed batch maximum refers to the final 192 updates. The selected
maximum describes the original sample before reshuffling.
