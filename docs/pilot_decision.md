# Sora v1 pilot decision

Keep the 19,358,528-parameter Haru decoder. Use one pass through all
11 dense blocks. Keep AdamW at 0.0008 for the tied embedding and
normalization weights. Keep Muon at 0.01 for the hidden matrices.
Raising AdamW to 0.0012 helped in short runs. The
[two longer pilots](long_rate.md#decision-after-both-runs) found no
consistent gain on public questions at 100M training targets.

## Evidence behind the decision

- [Optimization and review](schedule_results.md) compares matched
  initializations. At 2.62M targets, the higher AdamW rate lowered
  validation loss by 0.0560 and 0.0671. An independent CPU check found
  the largest improvement on rare tokens. At 5.24M targets with the
  original batch size, loss fell by 0.0657 and 0.0666 compared with
  historical results. The 2.62M models each gained 14
  answers on 1,152 development questions. Both paired tests gave
  p greater than 0.1. The evidence for a question-answering gain is weak.
- The block-five training reviewer used a cosine schedule that reduced
  its correction to zero. Only one of three seeds cleared the planned
  0.01 loss improvement. Keep this separate from the
  [five inference effort levels](models.md#optional-reasoning).
- [Topic sampling](domain.md) gained three answers on each seed
  compared with uniform sampling. The same mix lost four answers on
  one seed compared with the starting pilot. Keep uniform sampling.
- [Count practice](counts.md) helped on familiar wording. With new
  actions and a new object, the best run solved only two of 56 pairs
  without options. Its second seed solved none. Keep this loss off.

## Accounting for the first 84 runs

Count one completed training run per seed and setting. Include repeated
controls. Exclude evaluation-only passes, the interrupted startup and
the separate [restart check](schedule_results.md#restart-verification).

| Study | Completed runs |
| --- | ---: |
| Ten training schedules on two seeds | 20 |
| Three changes to the training conditions, three arms each, two seeds | 18 |
| Learning rates and a time comparison | 8 |
| Longer dense and cosine runs on three seeds, plus two higher-rate runs | 8 |
| Topic and order comparisons | 10 |
| Count objectives and uniform controls | 10 |
| Practice wording and weight | 8 |
| Original batch size with the higher rate | 2 |
| **Total** | **84** |

The same windows appear in multiple runs. Adding their token counts
would overstate the amount of training data. The T4 ran FP16 with
efficient scaled dot-product attention. The automatic backend selects
Flash Attention on supported newer GPUs.

## Follow-up at 100M targets

Two more runs repeated the first 320 updates of the
[64-row comparison](schedule.md#check-the-original-pilot-batch-size)
and continued to 6,104 updates. Each matched the original data order
and the historical 0.0008 control for its seed. At 100M targets the
validation loss changed by +0.000451 and -0.009767. The higher rate
lost 44 answers on seed 1337 and gained 52 on seed 1338 across the
same 15,428 public questions. See the [protocol and results](long_rate.md)
for the full curves and matched per-task comparisons.
No full pretraining run or model release is part of this study.

The [Open SLM Leaderboard](https://huggingface.co/spaces/AxiomicLabs/Open_SLM_Leaderboard)
snapshot on 2026-12-24 put Peregrine-V1 tenth below 50M parameters at
15.52616. PyraLM-10M-v2 ranked nineteenth at 12.03351. For the
[older 100M-token evaluation](../results/v4_100m_benchmark.json),
holding the four public results fixed would require 69.58% on ArithMark-4
to tie that tenth-place score. This is a conditional calculation.
We have no measured ArithMark-4 result or Sora rank. The two development
samples and synthetic counts cannot supply that score.

```sh
python -m haru.v4_target results/v4_100m_benchmark.json --target 15.52616
```
