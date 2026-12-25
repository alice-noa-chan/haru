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
