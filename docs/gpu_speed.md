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

## Reading the estimates

Haru v4 has 19,358,528 parameters, 30,985 production updates and
217,614,029 targets. The separate haru_large model has 98,752,000
parameters, 30,984 updates and 202,230,304 targets. Both use one GPU,
one microbatch of 64 windows and at most 256 targets per window.
The filled positions drive the vocabulary projection. The longest
window in each batch also affects the attention workload.

The code times synchronized training blocks and the additional work
between blocks. Throughput counts non-padding targets. The checkpoints
are real files on the host disk. Their measured cost includes the
filesystem cache and may change under sustained load. The short
schedule warms up over 12 steps and excludes all 64 initial updates
from steady throughput. Production warms up over 620 steps. The
benchmark does not estimate training quality.

For each run multiply projected seconds by the hourly quote and
divide by 3,600. A combined estimate adds the two sequential runs.
The quote includes an 80 GB disk. Provisioning, copying full packs,
the extra longest-batch check and downloading artifacts can add time.
The [provider billing guide](https://docs.vast.ai/guides/instances/pricing)
describes storage and bandwidth fees. Recheck prices before renting.

## December 25, 2026 measurements

The [raw results](../results/gpu_speed.json) cover ten rentals. Each
row below uses the driver-reported model and the rate of the actual
offer. Rates include the requested 80 GB disk. Throughput is measured
in thousands of non-padding targets per second. Minutes and dollar
amounts are projections for one full pass per model, run in sequence.

| GPU | USD/hour | Haru k/s | Large k/s | Haru min | Large min | Both USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 5080 | 0.276 | 179.3 | 54.1 | 20.4 | 62.9 | 0.383 |
| RTX 5090, mean of two | 0.481 | 239.4 | 92.0 | 15.3 | 37.3 | 0.422 |
| RTX 3090 | 0.196 | 88.5 | 30.9 | 41.3 | 110.3 | 0.494 |
| RTX 4080 | 0.264 | 98.2 | 43.6 | 37.3 | 78.4 | 0.509 |
| RTX 4090 | 0.422 | 110.5 | 56.3 | 33.2 | 61.1 | 0.664 |
| A100 SXM4 40 GB | 0.551 | 157.9 | 62.8 | 23.2 | 54.4 | 0.712 |
| A100 SXM4 40 GB, listed as PCIe | 0.689 | 119.5 | 60.3 | 30.7 | 56.7 | 1.003 |
| A100 PCIe 80 GB | 0.889 | 121.4 | 61.2 | 30.2 | 56.2 | 1.280 |
| H100 SXM 80 GB | 2.872 | 145.8 | 91.0 | 25.2 | 37.9 | 3.018 |

At these prices the 5090 saves about 31 minutes for four extra cents
over the 5080. At the observed 5090 price, the combined break-even
5080 rate is about $0.304/hour. These are comparisons of particular
hosts and this training configuration. Performance can vary with host
CPU, storage, sustained load and the selected kernels. The two 5090
rentals agreed within one percent for each model. An earlier
[real-story pilot](scale_results.md) on a different 5090 achieved only
37.8k targets/s for haru_large. The cause of that difference is unknown.
Check progress on the actual host before relying on an end time.
