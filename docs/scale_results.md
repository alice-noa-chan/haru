# What the Korean pilots showed

The [GPU records](../results/scale_gpu.json) include nine training runs,
eight final question reports, one longest-sample batch and a separate
restart comparison. One RTX 5090 ran PyTorch 2.12.1 with CUDA 13.0,
BF16, Flash Attention, Muon at 0.01 and AdamW at 0.0008. All comparison
arms used 128 batches of 64 stories, 12 warmup updates and cosine decay
to 10 percent. Within each seed the order hashes match. Each run saw
820,201 targets. Validation used the same first 256 unseen stories.

| Model | Parameters | NLL 1337 | NLL 1338 | Strict pairs 1337 / 1338 |
| --- | ---: | ---: | ---: | ---: |
| Transformer | 19,270,720 | 4.9794 | 4.9775 | 0 / 0 |
| 20M study | 19,271,552 | 4.8353 | 4.8379 | 0 / 0 |
| 50M study | 49,653,760 | 4.3772 | 4.3918 | 2 / 2 |
| haru_large | 98,752,000 | 4.2477 | 4.2475 | 0 / 0 |

All four arms used the large vocabulary. Haru v4 has 19,358,528
parameters and its own 8,192-entry vocabulary. None of these GPU
measurements were taken on the Haru v4 release configuration.

Lower loss is better. All eight comparisons reached their lowest
observed validation loss at the last update. At 100M the gap between
validation and the 128 seen rows ended at 0.078 and 0.004 nats. This
short prefix provides little evidence about later overfitting. The two
small models match linear weight counts. The larger models use more
compute per target. Two seeds on one set of documents cannot establish
a universal scaling law or isolate the value of a single design choice.

The 100M models retained their answer preference in all 48 pairs
even after the decisive fact changed. They gave plausible story fragments
but solved none of the eight open situations in a 32-token greedy budget.
For example, the broken watering can led to an unrelated bird or
drum sound. No useful idea satisfied the required constraints. The probes
are small development checks. They cannot establish creativity or any
public benchmark score.

## Throughput and recovery

The 100M pilot with microbatches of 16 processed 32,556 real targets/s.
The two runs with a single microbatch of 64 processed 37,703 and 37,852
targets/s. Peak PyTorch allocation reached 6.26 GiB. The longest pilot
row had 136 targets. The full pack can reach 256. Check its longest
batch on the actual machine before updating weights. The separate
two-update recovery check used a batch of two, activation checkpointing
and chunked logits. All 114 tensors were identical after restart.
This does not prove bitwise recovery under every kernel and batch size.

The private rental was destroyed after the reports were downloaded.
The recorded compute and disk charges were $0.092 and $0.004. The
[historical haru_large plan](../results/korean_main_plan.json) uses 202,230,304
targets after screening and dropping one partial batch. At the measured
rate this is about 1.49 hours of updates. Plan for 3 to 5 hours including
setup, validation, quality probes, saving, downloads and slower batches.
Allow up to 8 hours at $0.90/hour plus $2.80 for transfer and contingency.
Recheck current offers before renting. See the [launch instructions](main_story.md).

## Korean data choice

The [short CPU studies](../results/scale_cpu.json) used 8,192 targets per
run and AdamW. Here are two-seed mean validation losses for the 20M study.

| Training mix | Stories | Textbooks | Rules |
| --- | ---: | ---: | ---: |
| Stories only | 7.717 | 9.994 | 9.930 |
| 75% stories, 25% textbooks | 7.900 | 8.150 | 8.817 |
| 50% stories, 25% textbooks, 25% rules | 8.086 | 7.873 | 7.328 |

The recommended first run prioritizes Korean story loss. Mixing in
other sources improved their own validation scores at a cost to stories.
Keep the [language trial](languages.md) separate. General English,
Japanese and benchmark performance remain independent goals.
