# Training settings that survive changes in model size

## What has transferred to billion-parameter decoders?

### Takeaway
Treat a small model as a way to screen choices. Check the best settings again at an intermediate size. The strongest direct evidence here is a transfer from 50M to 7.2B using a specific parameterization. [Completed Hyperparameter Transfer, Figures 1 and 9](https://arxiv.org/pdf/2512.22382)

### Cited Findings
- The authors searched at 50M parameters and 1.6B tokens. They transferred the resulting settings to a 7.2B model trained on 143B tokens. Their per-module settings gave an estimated 1.32× training speedup over their transferred global settings at the larger scale. Their method adjusts for width, depth, batch and training duration. This was a comparison of training recipes. [Completed Hyperparameter Transfer, Figures 1 and 9](https://arxiv.org/pdf/2512.22382)
- In a separate test on a 483M target, a learning rate picked at 58M cost a little loss. The penalty was negligible when selected at 136M or above in this study. The authors discuss this as an empirical tradeoff. [Appendix A.1 and Figure 12](https://arxiv.org/pdf/2512.22382#page=15)
- On FineWeb, the NeurIPS 2025 study of optimizers found that Muon, SOAP and Shampoo with the authors' scaling rules achieved about 1.4× the compute efficiency of tuned AdamW across 190M to 1.4B. The advantage deteriorated with their standard parameterization. Their result combines a parameterization with a width-dependent independent weight decay. A compute ratio alone cannot predict rental time. [Hyperparameter Transfer Enables Consistent Gains of Matrix-Preconditioned Optimizers Across Scales, Figure 1](https://arxiv.org/pdf/2512.05620#page=2)

### Inferences
- Use the existing optimizer as a control for architecture tests. If trying another optimizer, give each its own search budget and record wall time, tokens and validation loss. Avoid copying a decay rule from a different optimizer implementation.
- For a new gate, separate gate weights from embeddings, attention projections and feed-forward matrices when logging update sizes. A group can stop learning while average loss stays finite.

### Gaps
- These papers give no universal cutoff for a useful proxy. They do not establish Haru's optimal learning rate, optimizer, token budget or multilingual gains.

## Which settings should change when the data budget grows?

### Takeaway
Track training steps, actual token batch size and unique data separately. A longer run at the same width can require a new learning rate and warmup schedule. [Yang et al., revised December 16, 2026](https://arxiv.org/pdf/2606.29158) and [Topollai and Choromanska, September 2026](https://arxiv.org/pdf/2609.33041)

### Cited Findings
- Yang et al. swept GPT-2-style models from 22M to 1.072B with budgets from 5B to 100B tokens. The optimum raw learning rate curved upward in log-log plots. The change in unit-normalized weight direction was closer to log-linear. With enough budget for fitting, extrapolation across token counts worked better than extrapolation across model sizes in their tests. [On the Nonlinearity of Learning Rate Scaling for LLM Training, pages 1–2](https://arxiv.org/pdf/2606.29158)
- A July 2026 preprint fits a loss law with model size, update count and batch size as separate variables. Its purpose is to predict how the best allocation changes, including when measured batches were suboptimal. [How to Allocate Your Tokens?](https://arxiv.org/pdf/2607.01487)
- A September 2026 study links warmup length to peak learning rate and training horizon. Its model includes regimes with little warmup, fixed warmup or warmup that grows with training duration. [Balancing Early Performance Sacrifices with Long-Term Gains](https://arxiv.org/pdf/2609.33041)
- In an October 2026 preprint on just 100M unique FineWeb tokens, a combined recipe tuned hyperparameters and used ensembles under repeated training. This is a data-constrained experiment. It cannot isolate the gain from a single model's extra epochs. [Improving Data-Constrained Scaling with Hyperparameter Transfer and Ensembling, pages 1–3](https://arxiv.org/pdf/2610.37842)

### Inferences
- First keep batch size in real targets and total target count fixed across widths. Next change one of batch size, number of optimizer steps or width at a time. For a longer production run, verify warmup and peak learning rate together on a short run at the target width.
- Count unique training positions, repeated exposures and generated practice examples separately. Scaling a fitted loss curve cannot establish conversational ability.

### Gaps
- The December study's minimum 5B-token horizon exceeds the original Haru Large run. Its coefficients would be an extrapolation for the existing checkpoint. [Original Haru runs](../../docs/main_story.md) and [Yang et al.](https://arxiv.org/pdf/2606.29158)

## What experiment could reject a scaling claim now?

### Takeaway
Run paired tests at matched width and data, then ask whether the change survives at a second width. The existing Haru releases differ on several axes. [Haru configuration](../../configs/architecture/20m.toml) and [Large configuration](../../configs/architecture/100m.toml)

### Cited Findings
- Haru and Large change width from 384 to 768, layers from 11 to 14, vocabulary from 8,192 to 16,384, KV heads from two to four and context from 1,024 to 2,048. [Haru](../../configs/architecture/20m.toml) and [Large](../../configs/architecture/100m.toml)
- The completed runs used 217,614,029 targets for 19,358,528 parameters and 202,230,304 targets for 98,752,000 parameters. That is roughly 11.24 and 2.05 targets per total parameter. These are descriptive ratios from separate tokenizers. [Training record](../../docs/main_story.md)

### Inferences
- Proposed test for the next pilot: use one tokenizer, one context length and identical ordered training windows. Hold depth, head dimension and the query-to-KV head ratio fixed while varying width. Tune the control and variant at the first width. Try 0.5×, 1× and 2× the transferred rate at the second width. Reuse seeds and validation passages for paired comparisons. Vary depth separately.
- At fixed intervals, log the distance between each weight matrix's unit-normalized old and new directions, excluding zero-norm cases and reporting their count. Also record gradient clipping frequency, gate saturation, finite losses and throughput. This adapts the effective-step diagnostic from [Yang et al.](https://arxiv.org/pdf/2606.29158#page=2).
- Reject a claim of stable transfer if the loss ranking reverses across widths, the best learning rate moves outside the sweep or the variant consistently loses on held-out story or general text beyond a predeclared tolerance. A short CPU check can expose instability. A positive result needs longer matched runs and a larger intermediate model before scheduling a billion-parameter run.

### Gaps
- The existing Haru results cannot isolate the effect of width. No new billion-parameter Haru experiment was run for this review.
