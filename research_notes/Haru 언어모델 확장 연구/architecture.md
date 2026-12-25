# Decoder architecture across model sizes

## Which changes have evidence at more than one size?

### Takeaway

Test normalization around the residual branches first. It has direct evidence across three dense model sizes and five training seeds per setting. Keep the existing attention gate as the baseline. [Kim et al., ICML 2025](https://arxiv.org/html/2502.02732v3#S4.T1) and [Haru attention](../../haru/architecture/attention.py).

### Cited Findings

- Kim et al. compared 400M, 1.5B and 3.2B parameters excluding embeddings. Each run saw 30B training tokens. The team swept learning rates and used five seeds. Peri-LN kept the residual path intact and normalized each branch before and after its transformation. It mainly used RMSNorm. [Paper, sections 3 and 4](https://arxiv.org/html/2502.02732v3) and [ICML proceedings](https://proceedings.mlr.press/v267/kim25u.html).
- On sampled C4 text, Pre-LN to Peri-LN evaluation loss went from 3.43 to 3.34 at 400M, 3.29 to 3.18 at 1.5B, and 3.20 to 3.11 at 3.2B. The corresponding mean task scores rose from 49.69 to 51.57, 53.71 to 56.55, and 56.69 to 58.56. The authors excluded divergent checkpoints when computing evaluation scores. [Table 1](https://arxiv.org/html/2502.02732v3#S4.T1).
- In a second study, Qiu et al. compared gates after scaled dot-product attention in dense 1.7B models and a 15B mixture of experts. Dense runs reduced feed-forward width to match parameter budgets. With 48 layers, 400B tokens and a peak learning rate of 0.004, average perplexity went from 7.421 to 7.370 with one sigmoid gate per query head and to 7.288 with a gate per output channel. [NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html) and [Table 2, rows 5, 8 and 9](https://arxiv.org/html/2505.06708v1#S3).

### Inferences

- Haru already uses learned per-head sigmoid gates after attention, plus query and key RMSNorm. A second scalar gate duplicates an existing mechanism. Two new learned output RMSNorm scales per block cost 2 × 14 × 768 = 21,504 parameters in Large. Adding only the two output norms is a branch ablation. The main Peri-LN design also uses embedding normalization. [Haru block](../../haru/architecture/attention.py), [Large settings](../../configs/architecture/100m.toml), [Peri-LN](https://arxiv.org/html/2502.02732v3).

### Gaps

- No cited experiment establishes quality gains for a Korean 98.75M model trained on 202M story targets or for a frozen model with output norms inserted after training. The model sizes, training duration and language distribution differ. [Haru run conditions](../../docs/main_story.md) and [Peri-LN setup](https://arxiv.org/html/2502.02732v3#S4).

## What recent results warn against extrapolating from proxies?

### Takeaway

Track the size of the gain across both model sizes and training durations. A large early advantage can shrink during a longer run even when the ranking holds. [Cross-layer routing, July 2026, Table 7](https://arxiv.org/pdf/2607.07953#page=16).

### Cited Findings

- The March 2026 Attention Residuals report compared five sizes from 194M to 528M active parameters. For each size it held hyperparameters fixed across variants, used an 8,192-token context and compared a PreNorm model with full or blockwise attention across layers. Block AttnRes reduced measured validation loss from 1.931 to 1.909 at 194M active parameters and 38.7B tokens, and from 1.719 to 1.693 at 528M active parameters and 119B tokens. The gap between full and blockwise routing fell from 0.010 to 0.001 at those endpoints. [Sections 5.1 and 5.2](https://arxiv.org/pdf/2603.15031#page=9).
- The authors also ran Kimi Linear at 48B total and 3B active parameters on 1.4T tokens. Their estimated 1.25× compute advantage came from fitted loss curves. It is not a measured speedup on Haru hardware. [Attention Residuals report](https://arxiv.org/pdf/2603.15031#page=9).
- A July 2026 preprint compared cross-layer value routing in Gated DeltaNet. The reported loss improvement fell from 0.0103 at 350M parameters and 1B tokens to 0.0059 at the same size and 15B tokens. The 1.3B model trained for 40B tokens improved by 0.0019. The final comparison changes size and duration together. The corresponding 1.3B DeltaNet comparison was missing. [Table 7 and section 6.6](https://arxiv.org/pdf/2607.07953#page=16).

### Inferences

- Delay deeper architectural changes until a smaller intervention has a measured baseline. In a future depth-routing trial, record both training throughput and peak memory alongside loss. A sparse model's active parameter count and its total parameter count are different comparison axes. [Attention Residuals](https://arxiv.org/abs/2603.15031).

### Gaps

- These preprints do not isolate an effect on the Korean dense decoder. Their architectures include mixture-of-experts or recurrent linear attention components. No verified conversion from their losses to Haru bits per character is available. [Attention Residuals](https://arxiv.org/abs/2603.15031) and [linear attention study](https://arxiv.org/abs/2607.07953).

## What can Haru check before a larger training run?

### Takeaway

Use the 20M and 100M profiles for inexpensive implementation and stability checks. Require independent evidence before treating a result as a scaling trend. [Haru profiles](../../docs/models.md) and [Peri-LN experimental design](https://arxiv.org/html/2502.02732v3#S4).

### Cited Findings

- Existing Haru and Large runs use different vocabulary sizes, and the Large model consumed 202,230,304 targets. The existing Large benchmark recorded 2 strict paired successes out of 48 even though story bits per character improved over earlier versions. [Training report](../../docs/main_story.md) and [family comparison](../../docs/haru_family.md).

### Inferences

- Run matched pairs within each size. Start both arms with identical shared weights and input order. Measure loss per character on the same Korean text, strict fact-pair accuracy, gradient norms, residual magnitudes by layer, throughput and peak memory. Retain failed seeds. Confirm cache parity, checkpoint recovery and exact behavior with the option disabled before longer runs. The published setup and existing Haru model differences motivate these controls. [Peri-LN](https://arxiv.org/html/2502.02732v3#S4) and [Haru runs](../../docs/main_story.md).
- Keep the original profile and weights intact. If the early comparison looks promising, repeat at higher token budgets and an intermediate dense scale with the same tokenizer, followed by a billion-parameter confirmation. Separate same-token and same-compute comparisons. Report both, since changed sequence lengths or parameter counts can change throughput. [Cross-layer routing duration results](https://arxiv.org/pdf/2607.07953#page=16) and [Attention Residuals scaling setup](https://arxiv.org/pdf/2603.15031#page=9).

### Gaps

- A CPU forward test can establish numerical behavior and compatibility. It cannot establish final downstream gains, long-run stability, or speed on the target GPU. No billion-parameter Haru comparison was available in the reviewed project reports. [Existing Haru limits](../../docs/dense_checks.md).
