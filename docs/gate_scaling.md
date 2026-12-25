# Compare attention updates across Haru sizes

Haru already applies a sigmoid to one logit per query head after attention
and before the output projection. [Qiu et al., Table 2](https://arxiv.org/html/2505.06708v1#S3)
reported lower perplexity with one gate per channel in a dense 1.7B model.
They trained full models. Here we adapt the last attention block in two
frozen Korean models. This smaller experiment cannot reproduce that result
or predict how a full model will scale.

## Results from three samples

Each cell is mean test bits per character across seeds 916, 917 and 918.
Lower is better. The [full record](../results/haru_gate_scaling.json)
includes validation loss, paired facts, sample digests and update hashes.

| Model | Domain | Frozen | Head update | Channel update |
| --- | --- | ---: | ---: | ---: |
| Haru | Stories | 1.0980 | 1.1010 | 1.0979 |
| Haru | Textbooks | 6.8081 | 6.7127 | 6.6012 |
| Haru | Wiki | 9.7286 | 9.5951 | 9.2849 |
| Haru | Web | 7.2436 | 7.1902 | 7.1286 |
| Large | Stories | 1.0895 | 1.0918 | 1.0902 |
| Large | Textbooks | 6.4979 | 6.4139 | 6.3086 |
| Large | Wiki | 9.1993 | 9.1075 | 8.8462 |
| Large | Web | 7.0876 | 7.0640 | 6.9861 |

The channel update used 4,608 additional weights on Haru and 9,216 on Large.
It outperformed the equally sized head update on all three general domains
at both scales in every run. Large story loss rose by 0.063% against the
frozen model. Samples can overlap between seeds. Each test panel is small.
The samples differ from the earlier output adapter study, so do not add
the two improvements or compare their absolute scores directly.

The separate 48-pair fact check stayed at 0/48 for Haru and 2/48 for Large
in every run. One Large channel run dropped from 50 to 49 correct individual
answers out of 96. The experiment supports further testing of channel gates
for language prediction. It gives no evidence of improved fact tracking.

## Two equal parameter budgets

Let D be the decoder width and H the number of query heads. The head update
learns a D by H projection of the normalized block input. It can adjust every
existing head logit independently. The channel update projects D channels to
H/2 and back to D, then adds a separate correction inside each head.
Both variants use D × H trainable weights. They have different effective
ranks and optimizer dynamics. Their runtime need not be equal.

The last projection starts at zero. Both gates start from the old logits,
with possible floating point rounding differences in the sigmoid.
Earlier blocks, the vocabulary projection and KV cache layout stay fixed.
The original checkpoint format and the default decoder path are unchanged.

## Reproduce the paired experiment

```powershell
python -m checks.gate_scaling --seed 916 --output runs/gate-scaling/seed916
python -m haru.inference --profile haru_large --base runs/haru_large-main/best.pt --tokenizer runs/haru-screened/tokenizer.json --gate-update runs/gate-scaling/seed916/haru_large-channel.pt --prompt "비가 그치고"
```

The sampler checks both tokenizers against the same passages. The first word
is the prompt. Each continuation has 64 Unicode characters including the first
space. Each domain contributes 32 training, 12 validation and 20 test passages
per run. A seed controls the sample, batch order and channel initialization.
Each fit takes two epochs with AdamW at 0.003. Training reuses the final block's
input and masks padding and prompt targets. The comparison uses the final update.
Raw source text and local weights stay outside the repository.

Repeat the training command with seeds 917 and 918 and matching output
directories. Then run the paired fact check. The check verifies the update
hashes and reuses only the input states before the final block.

```powershell
python -m checks.gate_retention runs/gate-scaling/seed916 runs/gate-scaling/seed917 runs/gate-scaling/seed918 --output runs/gate-scaling/comparison.json
```

This can compare two ways to adapt an existing checkpoint. The tokenizers,
training histories and depths of the two checkpoints differ. A separate
width study must hold these factors fixed.
