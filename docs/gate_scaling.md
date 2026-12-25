# Compare attention updates across Haru sizes

Haru already applies a sigmoid to one logit per query head after attention
and before the output projection. [Qiu et al., Table 2](https://arxiv.org/html/2505.06708v1#S3)
reported lower perplexity with one gate per channel in a dense 1.7B model.
They trained full models. Here we adapt the last attention block in two
frozen Korean models. This smaller experiment cannot reproduce that result
or predict how a full model will scale.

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

This can compare two ways to adapt an existing checkpoint. The tokenizers,
training histories and depths of the two checkpoints differ. A separate
width study must hold these factors fixed.
