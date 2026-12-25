# Test what scales before growing Haru

## What the local experiments found

The [matched attention trial](../docs/gate_scaling.md) tested both trained
checkpoints with three samples. Channel corrections improved general Korean
prediction more than head corrections at the same parameter budget. Large
story loss rose by 0.063% against the frozen model. The strict fact score
stayed at 2 of 48 pairs. Keep the correction optional.

The [controlled width trial](../docs/peri_scaling.md) paired 44 short runs
at 2.09M, 6.24M and 12.47M parameters. Extra normalization reduced loss in
21 of 22 matched comparisons. Each run used only 4,096 targets and clipped
every update. These results prioritize a longer normalization test with
different clipping settings. Larger shapes up to 5.61B were counted only.

## How to choose the next scale

Use Haru and Haru Large to screen changes, then repeat the strongest comparison at an intermediate size before training a model with billions of parameters. **The first question is whether a change helps both sizes on the same Korean text.** The second is whether it still helps when only width changes. The existing models also differ in depth, vocabulary, context length and the amount of training per parameter, so they can answer only the first question ([Haru settings](../configs/architecture/20m.toml), [Large settings](../configs/architecture/100m.toml), [training record](../docs/main_story.md)). Test a small change to the attention gate on the existing checkpoints. For the next run from scratch, compare normalization around each residual branch and reserve enough training time to see if early gains last. Treat story quality, general Korean prediction and sensitivity to changed facts as separate outcomes.

## Haru already has the cheaper attention gate

Haru scales each attention head with a learned sigmoid before the output projection ([Haru block](../haru/architecture/attention.py)). In a 1.7B dense decoder trained on 400B tokens, the average perplexity was **7.421 without a gate, 7.370 with a gate per head and 7.288 with a gate per channel**. The authors adjusted feed-forward width to match parameter counts ([Qiu et al., Table 2](https://arxiv.org/html/2505.06708v1#S3)). This makes a channel gate worth testing. A small correction to the final block of a frozen model answers a narrower question than training gates throughout the network. Compare it with a head correction of equal size, start both with zero change to the original gate logits, and retain the untouched decoder as a third control.

For a new model, normalization has useful evidence across several sizes. Peri-LN normalizes the inputs and outputs of the attention and feed-forward branches. At **400M, 1.5B and 3.2B non-embedding parameters**, C4 loss fell from 3.43 to 3.34, 3.29 to 3.18 and 3.20 to 3.11. Each model saw 30B tokens. The authors used five seeds and excluded divergent checkpoints from evaluation scores ([Kim et al., Table 1](https://arxiv.org/html/2502.02732v3#S4.T1)). Adding only the two branch output norms would cost Large 21,504 scale parameters. Label that version separately because the full design also normalizes embeddings. Count failed runs when comparing stability.

## Hold the tokenizer fixed when testing width

The original runs used about **11.24 targets per parameter for Haru and 2.05 for Large** ([training record](../docs/main_story.md)). Compare bits per character on identical passages for these checkpoints. For a controlled follow-up, hold tokenizer, layer count, head dimension, query-to-key/value head ratio, context, data order, target count and batch size in real targets fixed. Then change width. Repeat depth and training-duration tests separately. One 2026 preprint found that a routing improvement at 350M shrank from 0.0103 to 0.0059 loss units as training grew from 1B to 15B tokens. Its linear-attention architecture differs from Haru, but the result shows why a single early measurement can mislead ([Table 7](https://arxiv.org/pdf/2607.07953#page=16)).

Published training recipes have crossed a large size gap. One study transferred settings from **50M to 7.2B** using explicit rules for width, depth, batch and duration. In a separate 483M test, choosing a learning rate at 58M incurred a small loss penalty. At 136M the penalty was negligible in that setup ([Completed Hyperparameter Transfer](https://arxiv.org/pdf/2512.22382)). For Haru, try half, once and twice the transferred learning rate at an intermediate width. Expand the range if the best result falls on an edge. Track clipping frequency, gate saturation, peak memory and actual targets per second. A December 2026 revision found nonlinear changes in optimal learning rates across 22M to 1.072B models. Its smallest budget was 5B tokens, well above Haru's first run ([Yang et al.](https://arxiv.org/pdf/2606.29158)).

## Better general text prediction can hide lost skills

The optional Large output layer lowered textbook loss by **12.1%**, raised story loss by **1.9%** and left strict fact pairs at **2/48** ([paired Haru results](../results/haru_large_domain_shared.json)). A 2026 replay preprint reports a related tradeoff when transferring a curriculum from 4B to a 35B model with about 3B active parameters. Compared with fixed replay, validation forgetting improved from 0.027 to 0.024 while task forgetting worsened from 0.044 to 0.050 ([Replay on Demand, Table 1](https://arxiv.org/html/2609.40089v1)). Keep a separate task check even when validation loss improves.

Start with a fixed mixture and a staged alternative that revisits stories where the model has lost ground. Score those stories only in the training pool. Match total targets and compare with random replay at the same volume. In RegMix-D, adapting the mix during training raised the 13-task mean from 47.43 to 48.25 at 1B across five seeds. At 7B it rose from 55.91 to 56.94 in a single run ([Zhao et al., Table 1](https://aclanthology.org/2026.findings-aacl.84.pdf)). The exact mixture for Korean remains open. Track unique tokens and repeated exposures separately for every language added.

## Conclusion

Before selecting a larger run, agree on the maximum acceptable story regression and the minimum fact-pair score. Compare candidates on validation data, then evaluate the selected recipe on fresh passages and ask Korean readers to judge coherence and constraint following. If the ranking reverses across sizes, spend the next experiment isolating the cause. If it holds, repeat at a longer horizon and measure the cost of reaching the same quality on the intended GPU. That cost gives a more useful basis for a billion-parameter training decision than a short run's final loss alone.
